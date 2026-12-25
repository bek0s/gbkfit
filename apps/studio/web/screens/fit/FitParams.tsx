// The parameters of a fit, a tab of its sheet: one list, which the keyboard
// moves through, as the parameters of a galaxy (see the galaxy's Params):
// each a row (see ParamRow: its title, its start or value in its box, its
// unit, free or fixed; opened, its slider over its fit range, or over a
// span of the screen's own, and its step, if the fitter takes one) grouped
// by what makes it (a component of a galaxy, its mass, a lens, an
// observation), with how many are free, fixed and tied. A search finds them by title or name. An edit goes to the
// fit's own layer (in its names: a property replaced whole), and a value
// of its own can go back to what the layers before give it; or, as
// chosen, to the values of its galaxy (or lens), kept with its piece by
// the Studio's convention (params/<piece>, in its own names; made if it
// is not there, its layer then laid out in the fit), for every fit that
// uses it: the fit's own value of it goes, as it would hide it.
//
// Keys, the list focused: Up and Down move; a digit (or a minus) starts
// typing the value, Enter sets it; F frees or fixes it; Enter opens it
// (and closes it); Escape closes it; / finds.
import { useQueryClient } from '@tanstack/react-query';
import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { api, data } from '../../api/client';
import { blockPath, keys, useCreateBlock, useProject, useUpdateBlock } from '../../api/queries';
import { ProblemField } from '../../components/Problems';
import { isObject, titled, type Defs } from '../../components/schema';
import { Segments } from '../../components/ui/inputs';
import { NumberInput, ParamRow, Row } from '../../components/ui/rows';
import { unitText } from '../../components/units';
import { componentName, componentsOf } from '../galaxy/options';
import { naturalSpan, settingOf, stepOf, withFreedom, withRange, withStep, withValues, type Param, type Setting } from '../../components/params';
import { useStepOption, type StepOption } from './fitter';
import type { SetupDraft } from './FitScreen';
import type { SetupParam } from './Recipe';
import { itemsOf, ownProperties, sourceOf, withItems, withOwnProperty, type Options } from './recipe';

// The reach of the sliders of the lengths and positions of a fit that has
// no fit range for them (arcsec): about the half-width of the field of an
// observation of a nearby galaxy (the span of a row is editable)
const FIELD = 120;

// A group of the list: what makes its parameters (e.g. a component of a
// galaxy), by its title and what it is
interface Group {
  key: string;
  title: string;
  sub: string;
  params: SetupParam[];
}

export function FitParams({
  project,
  path,
  setup,
  draft,
  params,
  valued,
  galaxies,
  defs,
}: {
  project: string;
  path: string;
  setup: Options;
  draft: SetupDraft;
  params: SetupParam[];
  // (the pieces that have values, params/<piece>)
  valued: Set<string>;
  // The options of each galaxy of the fit, in its order (null: not read)
  galaxies: (Options | null)[];
  defs: Defs | undefined;
}) {
  const [to, setTo] = useState<'fit' | 'pieces'>('fit');
  const client = useQueryClient();
  const update = useUpdateBlock();
  const create = useCreateBlock(project);
  const info = useProject(project).data;
  const [writing, setWriting] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState<string | null>(null);
  const [opened, setOpened] = useState<string | null>(null);
  const list = useRef<HTMLDivElement>(null);
  const find = useRef<HTMLInputElement>(null);
  const setupFile = path.slice(project.length + 1);
  const placed = [...itemsOf(setup, 'galaxies'), ...itemsOf(setup, 'lenses')];
  const pieceOf = (item: string) => placed.find((it) => (it.name ?? '') === item)?.piece ?? null;
  const pieceNames = [...new Set(placed.map((it) => it.piece).filter((n): n is string => n !== null))];
  const own = ownProperties(setup);
  const step = useStepOption(project, setup.fitter, defs);

  // (each parameter with its properties as the layers give them, as one
  // of a galaxy is: for the settings of the galaxy's own rows)
  const properties = useMemo(() => Object.assign({}, ...params.map((p) => p.properties)) as Record<string, unknown>, [params]);
  const settings = useMemo(() => new Map(params.map((p) => [p.name, settingOf(properties, asParam(p))])), [params, properties]);
  const counts = countsOf([...settings.values()]);

  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const shown = params.filter((p) => words.every((w) => `${p.title ?? ''} ${p.name}`.toLowerCase().includes(w)));
  // (in the order of their first parameters, each with all of its own)
  const byKey = new Map<string, Group>();
  for (const p of shown) {
    const g = groupOf(p, setup, galaxies, defs);
    const group = byKey.get(g.key);
    if (group) group.params.push(p);
    else byKey.set(g.key, { ...g, params: [p] });
  }
  const groups = [...byKey.values()];
  const order = groups.flatMap((g) => g.params.map((p) => p.name));
  const current = selected !== null && order.includes(selected) ? selected : null;

  useEffect(() => {
    if (current) list.current?.querySelector(`[data-name="${current}"]`)?.scrollIntoView({ block: 'nearest' });
  }, [current]);
  // (/ finds, from anywhere on the page but a field)
  useEffect(() => {
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (event.key !== '/' || (event.target instanceof HTMLElement && event.target.closest('input, textarea, [contenteditable]'))) return;
      event.preventDefault();
      find.current?.focus();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  // (a property of a parameter, where the edits go)
  const set = async (key: string, property: unknown) => {
    const param = params.find((p) => p.name === key);
    const piece = param ? pieceOf(param.item) : null;
    if (to === 'fit' || piece === null || property === undefined || !param) {
      draft.edit((s) => withOwnProperty(s, key, property));
      return;
    }
    const ownKey = param.item ? key.slice(param.item.length + 1) : key;
    const file = blockPath(project, info, 'params', piece);
    const exists = valued.has(piece);
    setWriting(null);
    try {
      const content = exists ? await client.fetchQuery({ queryKey: keys.piece(file), queryFn: () => data(api.GET('/api/v1/pieces/{path}', { params: { path: { path: file } } })) }) : {};
      const options = isObject(content) ? content : {};
      const next = { ...(isObject(options.properties) ? options.properties : {}), [ownKey]: property };
      if (exists) await update.mutateAsync({ path: file, content: { ...options, properties: next } });
      else await create.mutateAsync({ folder: 'params', name: piece, content: { properties: next } });
    } catch (error) {
      setWriting(error instanceof Error ? error.message : String(error));
      return;
    }
    draft.edit((s) => {
      const next = withOwnProperty(s, key, undefined);
      return exists ? next : withItems(next, 'galaxies', itemsOf(next, 'galaxies'), new Set([...valued, piece]));
    });
    void client.invalidateQueries({ queryKey: keys.view('setup') });
  };

  const onKey = (event: KeyboardEvent<HTMLDivElement>) => {
    // (a value typed in a row, set or left: the keys to the list again)
    if (event.target !== list.current) {
      if ((event.key === 'Enter' || event.key === 'Escape') && (event.target as HTMLElement).matches('.gp-list input.sh-num')) requestAnimationFrame(() => list.current?.focus());
      return;
    }
    if (current === null) {
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
        event.preventDefault();
        setSelected(order[0] ?? null);
      }
      return;
    }
    const at = order.indexOf(current);
    const p = params.find((each) => each.name === current)!;
    const setting = settings.get(current)!;
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      setSelected(order[Math.max(0, Math.min(order.length - 1, at + (event.key === 'ArrowDown' ? 1 : -1)))]);
    } else if (event.key === 'Enter') {
      event.preventDefault();
      setOpened(opened === current ? null : current);
    } else if (event.key === 'f' || event.key === 'F') {
      event.preventDefault();
      if (setting.kind === 'fixed' || setting.kind === 'free') void set(p.name, withFreedom(properties[p.name], asParam(p), setting, setting.kind !== 'free', naturalSpan(asParam(p), setting.values, FIELD)));
    } else if (/^[0-9.-]$/.test(event.key)) {
      list.current?.querySelector<HTMLInputElement>(`[data-name="${current}"] input.sh-num`)?.focus();
    } else if (event.key === 'Escape') setOpened(null);
  };

  return (
    <div className="gp fx-params">
      <p className="fx-params-count">{params.length ? [`${counts.free} free`, `${counts.fixed} fixed`, counts.tied && `${counts.tied} tied`].filter(Boolean).join(' · ') : 'None yet'}</p>
      <div className="fx-params-tools">
        <label className="gp-find">
          <input ref={find} value={query} onChange={(event) => setQuery(event.currentTarget.value)} placeholder="Find a parameter" aria-label="Find a parameter" onKeyDown={(event) => event.key === 'Escape' && (setQuery(''), list.current?.focus())} />
          <span className="gp-kbd">/</span>
        </label>
        {pieceNames.length > 0 && (
          <span className="fx-edits-to">
            <span className="ob-label">Edits go to</span>
            <Segments
              label="Where an edit of a parameter goes"
              value={to}
              onChange={setTo}
              items={[
                { value: 'fit', label: 'This fit', title: 'Its own values: the galaxies keep theirs, for their other fits' },
                { value: 'pieces', label: pieceNames.length === 1 ? pieceNames[0] : 'Their galaxies', title: 'The values of each galaxy (params/<galaxy>): every fit that uses it changes' },
              ]}
            />
          </span>
        )}
      </div>
      <ProblemField path={['params']} label="The parameters">
      <div
        className="gp-list"
        ref={list}
        tabIndex={0}
        onKeyDown={onKey}
        onClick={(event) => {
          const target = event.target as HTMLElement;
          if (list.current?.contains(target) && !target.closest('input, button, textarea')) list.current.focus();
        }}
        aria-label="The parameters"
        aria-activedescendant={current ? `fp-${current}` : undefined}
      >
        {groups.length === 0 && <p className="sh-note">{params.length ? 'None matches.' : 'The parameters show once the fit has galaxies and observations the library can set up.'}</p>}
        {groups.map((g) => (
          <div key={g.key} className="gp-group">
            <div className="gp-ghead">
              {g.title}
              {g.sub && <span className="fx-ghead-sub">{g.sub}</span>}
            </div>
            {g.params.map((p) => (
              <ProblemField key={p.name} path={['params', 'properties', p.name]} label={p.name}>
              <div id={`fp-${p.name}`} data-name={p.name}>
                <ParamLine
                  param={p}
                  setting={settings.get(p.name)!}
                  property={properties[p.name]}
                  from={sourceOf(p.source, setupFile)}
                  own={p.name in own}
                  step={step}
                  open={opened === p.name}
                  onOpen={() => {
                    setSelected(p.name);
                    setOpened((o) => (o === p.name ? null : p.name));
                  }}
                  current={current === p.name}
                  onSet={(property) => void set(p.name, property)}
                />
              </div>
              </ProblemField>
            ))}
          </div>
        ))}
      </div>
      </ProblemField>
      {writing && <p className="fx-problem">{writing}</p>}
      <div className="gp-foot">
        <span>
          <span className="gp-kbd">↑</span>
          <span className="gp-kbd">↓</span>move
        </span>
        <span>
          <span className="gp-kbd">0–9</span>type the value
        </span>
        <span>
          <span className="gp-kbd">F</span>free / fixed
        </span>
        <span>
          <span className="gp-kbd">Enter</span>open
        </span>
      </div>
    </div>
  );
}

// A parameter of the fit as a row: as one of a galaxy (its start, or its
// value, free or fixed; opened, its slider and fit range, its step, if
// the fitter takes one, and where its properties come from), or, of a tie
// or a value set element by element, what it is, read only (but the step
// of free elements, one for all)
function ParamLine({
  param,
  setting,
  property,
  from,
  own,
  step,
  open,
  onOpen,
  current,
  onSet,
}: {
  param: SetupParam;
  setting: Setting;
  property: unknown;
  from: { label: string; own: boolean } | null;
  own: boolean;
  step: StepOption | null;
  open: boolean;
  onOpen: () => void;
  current: boolean;
  onSet: (property: unknown) => void;
}) {
  const p = asParam(param);
  const unit = unitText(param.unit);
  const note = (
    <span className="fx-from-note">
      {param.name}
      {' · '}
      {from ? (
        <>
          from <span data-own={from.own || undefined}>{from.label}</span>
          {from.own && own && (
            <button type="button" className="fx-from-x" aria-label={`Take the value of this fit of ${param.name} out`} title="Take it out: back to the value before" onClick={() => onSet(undefined)}>
              ×
            </button>
          )}
        </>
      ) : (
        'its default'
      )}
    </span>
  );
  const stepLine = step && setting.kind === 'free' && <StepLine step={step} value={stepOf(property)} name={param.name} onChange={(v) => onSet(withStep(property, v))} />;
  if (param.size === 1 && (setting.kind === 'fixed' || setting.kind === 'free')) {
    const number = setting.values[0] ?? param.default ?? 0;
    const natural = naturalSpan(p, [number], FIELD);
    return (
      <ParamRow
        param={p}
        title={param.title ?? param.name}
        titleProps={{ title: param.desc ?? undefined }}
        value={setting.kind === 'free' ? { number, free: true, min: setting.min, max: setting.max } : { number, free: false }}
        natural={natural}
        unit={unit}
        open={open}
        onOpen={onOpen}
        onValue={(v) => onSet(withValues(property, p, [v], false))}
        onDone={() => setting.kind === 'free' && (number < (setting.min ?? number) || number > (setting.max ?? number)) && onSet(withValues(property, p, [number]))}
        onFree={(free, span) => onSet(withFreedom(property, p, setting, free, span))}
        onRange={(end, v) => {
          if (setting.kind !== 'free') return;
          const [min, max] = [setting.min ?? natural[0], setting.max ?? natural[1]];
          onSet(withRange(property, end === 'min' ? v : min, end === 'max' ? v : max));
        }}
        note={open ? note : undefined}
        current={current}
      >
        {stepLine}
      </ParamRow>
    );
  }
  // (a tie, a value per element, or properties by element: in the file)
  const text = setting.kind === 'tied' ? `= ${setting.expression}` : `${param.size} values`;
  return (
    <Row
      title={param.title ?? param.name}
      titleProps={{ title: param.desc ?? undefined }}
      sub={open && stepLine ? note : param.name}
      open={open && Boolean(stepLine)}
      onOpen={stepLine ? onOpen : undefined}
      box={<span className="sh-num ob-ro fx-ro" title={setting.kind === 'tied' ? 'Tied: its value follows the expression' : 'A value per element (e.g. per ring), set in the file'}>{text}</span>}
      wideBox
      pill={setting.kind === 'tied' ? <span className="sh-state" data-kind="tied">tied</span> : undefined}
      current={current}
    >
      {open && stepLine}
    </Row>
  );
}

// The step of a free parameter, in the columns of its row: typed, or
// cleared, for that of the fitter
function StepLine({ step, value, name, onChange }: { step: StepOption; value: number | 'several' | null; name: string; onChange: (value: number | null) => void }) {
  return (
    <>
      <span className="fx-step" title={step.desc}>
        {step.title}
      </span>
      <NumberInput
        value={typeof value === 'number' ? value : undefined}
        label={`${step.title}: ${name}`}
        placeholder={value === 'several' ? 'several' : step.given === null ? 'auto' : String(step.given)}
        valid={(v) => Number.isFinite(v) && v > 0}
        onChange={onChange}
        onClear={() => onChange(null)}
      />
    </>
  );
}

// How many parameters of the fit are free, fixed and tied, of their
// settings (those set otherwise, e.g. by elements apart, in none)
export function countsOf(settings: Setting[]): { free: number; fixed: number; tied: number } {
  const count = (kind: Setting['kind']) => settings.filter((setting) => setting.kind === kind).length;
  return { free: count('free'), fixed: count('fixed'), tied: count('tied') };
}

// The setting of a parameter of the fit, by its properties
export function settingOfParam(param: SetupParam): Setting {
  return settingOf(param.properties, asParam(param));
}

// A parameter of the fit, as one of a galaxy (its owner relative to the
// galaxy that makes it), for the parts of the galaxy's rows
export function asParam(param: SetupParam): Param {
  return { ...param, owner: param.owner[0] === 'galaxies' ? param.owner.slice(2) : [] };
}

// The group of a parameter: the component of a galaxy that makes it (its
// name, and its type), the mass or the rest of a galaxy, a lens, or the
// item it is of (e.g. an observation, of its offsets)
function groupOf(param: SetupParam, setup: Options, galaxies: (Options | null)[], defs: Defs | undefined): { key: string; title: string; sub: string } {
  const [section, index, part, at] = param.owner;
  const several = itemsOf(setup, 'galaxies').length > 1;
  if (section === 'galaxies' && typeof index === 'number') {
    const item = itemsOf(setup, 'galaxies')[index];
    const prefix = several ? `${item?.name ?? `galaxy ${index + 1}`} · ` : '';
    const options = galaxies[index];
    if (part === 'components' && typeof at === 'number') {
      const component = options ? componentsOf(options)[at] : undefined;
      const type = component && typeof component.type === 'string' ? titled(defs, 'component', component.type).label.toLowerCase() : '';
      return { key: `g${index}/c${at}`, title: `${prefix}${componentName(component, at)}`, sub: type };
    }
    if (part === 'mass') return { key: `g${index}/mass`, title: `${prefix}mass`, sub: '' };
    return { key: `g${index}`, title: `${prefix}galaxy`, sub: '' };
  }
  if (section === 'lenses' && typeof index === 'number') {
    const item = itemsOf(setup, 'lenses')[index];
    return { key: `l${index}`, title: item?.name ?? `lens ${index + 1}`, sub: 'lens' };
  }
  return { key: `i/${param.item}`, title: param.item || 'other', sub: '' };
}
