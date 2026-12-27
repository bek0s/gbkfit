// The parameters of a fit, a tab of its sheet: one list, which the keyboard
// moves through, as the parameters of a galaxy (see the galaxy's Params):
// each a row (see FitRow: its value, its limits, whether the fit frees it;
// opened, its slider and its other options) grouped by what makes it (a
// component of a galaxy, its mass, a lens, an observation), under a title
// that stays in sight and names the columns; with how many are free, fixed
// and tied. A search finds them by title or name. An edit goes to the
// fit's own layer (in its names: a property replaced whole), and a value
// of its own can go back to what the layers before give it; or, as
// chosen, to the values of its galaxy (or lens), kept with its piece by
// the Studio's convention (params/<piece>, in its own names; made if it
// is not there, its layer then laid out in the fit), for every fit that
// uses it: the fit's own value of it goes, as it would hide it. Values of
// the fit that no parameter takes any more (e.g. of a component since
// taken out of its galaxy) stand before the others, to be removed.
//
// Keys, the list focused: Up and Down move; a digit (or a minus) starts
// typing the value, Enter sets it; F frees or fixes it; T ties it to an
// expression; Enter opens it (and closes it); Escape closes it; / finds.
import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { useCreateBlock, useReadBlocks, useUpdateBlock } from '../../api/queries';
import { ProblemField } from '../../components/Problems';
import { isObject, titled, type Defs, type Path } from '../../components/schema';
import { Button } from '../../components/ui/basics';
import { Segments } from '../../components/ui/inputs';
import { componentName, componentsOf } from '../galaxy/options';
import { settingOf, tieChoices, tiedValues, withFreedom, withValues, type Param, type Setting } from '../../components/params';
import { useFreeOptions } from './fitter';
import { FitRow, priorText, settingText } from './FitRow';
import type { EditedBlock } from '../editing';
import type { SetupParam } from './Recipe';
import { currentProperties, itemsOf, leftoverKeys, ownProperties, pieceProperty, sourceOf, withItems, withOwnProperty, type Options } from './recipe';
import { radiiOf } from './resultValues';

// The reach of the sliders of the lengths and positions of a fit that have
// no limits (arcsec): about the half-width of the field of an observation
// of a nearby galaxy
const FIELD = 120;

// What the limits are to a sampler
const PRIOR_NOTE = 'The sampler takes every value between them as equally likely before the data, unless the parameter has a prior of its own';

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
  described,
  valued,
  galaxies,
  derived = {},
  jointPriors = [],
  defs,
}: {
  project: string;
  path: string;
  setup: Options;
  draft: EditedBlock;
  params: SetupParam[];
  // Whether they are those of the setup as it is (else as it was before)
  described: boolean;
  // (the pieces that have values, params/<piece>)
  valued: Set<string>;
  // The options of each galaxy of the fit, in its order (null: not read)
  galaxies: (Options | null)[];
  // What its file has beside the parameters, shown as text: the
  // expressions of its derived values, by name, and its priors on several
  // parameters
  derived?: Record<string, string>;
  jointPriors?: Options[];
  defs: Defs | undefined;
}) {
  const [to, setTo] = useState<'fit' | 'pieces'>('fit');
  const read = useReadBlocks(project);
  const update = useUpdateBlock();
  const create = useCreateBlock(project);
  const [writing, setWriting] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState<string | null>(null);
  // (the row open, and the one whose tie is being typed)
  const [opened, setOpened] = useState<string | null>(null);
  const [tying, setTying] = useState<string | null>(null);
  const list = useRef<HTMLDivElement>(null);
  const find = useRef<HTMLInputElement>(null);
  const setupFile = path.slice(project.length + 1);
  const placed = [...itemsOf(setup, 'galaxies'), ...itemsOf(setup, 'lenses')];
  const pieceOf = (item: string) => placed.find((it) => (it.name ?? '') === item)?.piece ?? null;
  const pieceNames = [...new Set(placed.map((it) => it.piece).filter((n): n is string => n !== null))];
  const own = ownProperties(setup);
  const takes = useFreeOptions(project, setup.fitter, defs);

  // (a property on its way to the values of a galaxy, by its key, until
  // the fit is described with it: written, and none after it on its way)
  const [sent, setSent] = useState<Record<string, unknown>>({});
  const underWay = useRef(0);
  useEffect(() => {
    if (underWay.current === 0) setSent((all) => (Object.keys(all).length ? {} : all));
  }, [params]);
  // (each parameter with its properties as the layers give them; those
  // just edited as they are, before the library has described the fit)
  const properties = useMemo(() => ({ ...currentProperties(setup, params), ...sent }), [params, setup, sent]);
  const settings = useMemo(() => new Map(params.map((p) => [p.name, settingOf(properties, asParam(p))])), [params, properties]);

  // (as the last description of the setup as it is has them)
  const leftover = useRef<string[]>([]);
  if (described) leftover.current = leftoverKeys(setup, params);
  const leftovers = leftover.current.filter((key) => key in own);

  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const shown = params.filter((p) => words.every((w) => `${p.title ?? ''} ${p.name}`.toLowerCase().includes(w)));
  const groups = groupsOf(shown, setup, galaxies, defs);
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

  // (the piece whose values the edits of a parameter go to; null: the fit)
  const pieceToEdit = (param: SetupParam | undefined) => (to === 'pieces' && param ? pieceOf(param.item) : null);
  // (a property of a parameter, where the edits go)
  const set = (key: string, property: unknown) => {
    const param = params.find((p) => p.name === key);
    const piece = pieceToEdit(param);
    // (a tie to a parameter of another galaxy: of the fit alone)
    const inPiece = param ? pieceProperty(property, param.item, params) : null;
    if (piece === null || property === undefined || inPiece === null || !param) {
      draft.edit((s) => withOwnProperty(s, key, property));
      return;
    }
    setSent((all) => ({ ...all, [key]: property }));
    setWriting(null);
    underWay.current += 1;
    const ownKey = param.item ? key.slice(param.item.length + 1) : key;
    writes.current = writes.current
      .then(() => write(piece, key, ownKey, inPiece))
      .catch((error: unknown) => {
        setWriting(error instanceof Error ? error.message : String(error));
        setSent({});
      })
      .finally(() => (underWay.current -= 1));
  };
  // (the edits of the values of galaxies, one after the other: each is of
  // the file as the one before left it)
  const writes = useRef(Promise.resolve());
  const write = async (piece: string, key: string, ownKey: string, property: unknown) => {
    // (in the values as they are now, which may have changed elsewhere)
    const [{ path: file, content }] = await read([{ folder: 'params', name: piece }]);
    const exists = content !== undefined;
    const next = { ...(isObject(content?.properties) ? content.properties : {}), [ownKey]: property };
    if (exists) await update.mutateAsync({ path: file, content: { ...content, properties: next } });
    else await create.mutateAsync({ folder: 'params', name: piece, content: { properties: next } });
    draft.edit((s) => {
      const next = withOwnProperty(s, key, undefined);
      return exists ? next : withItems(next, 'galaxies', itemsOf(next, 'galaxies'), new Set([...valued, piece]));
    });
  };
  // (a property as a slider is dragged: written in the values of a galaxy
  // once it is let go)
  const move = (param: SetupParam, property: unknown) => {
    if (pieceToEdit(param) === null) set(param.name, property);
    else setSent((all) => ({ ...all, [param.name]: property }));
  };
  const moved = (param: SetupParam) => {
    if (pieceToEdit(param) !== null && param.name in sent) set(param.name, sent[param.name]);
  };
  // (what a parameter was as it was fixed here, for its limits as it is
  // freed again)
  const fixed = useRef(new Map<string, unknown>());
  const setFree = (param: SetupParam, free: boolean) => {
    const [p, setting, property] = [asParam(param), settings.get(param.name)!, properties[param.name]];
    if (setting.kind !== 'fixed' && setting.kind !== 'free') return;
    if (!free) fixed.current.set(param.name, property);
    const before = setting.kind === 'fixed' ? fixed.current.get(param.name) : undefined;
    set(param.name, before === undefined ? withFreedom(property, p, free) : withValues(before, p, setting.values));
  };
  // (the property a parameter had as it was tied here, where the edits
  // went: none, that of its galaxy)
  const untied = useRef(new Map<string, unknown>());
  // (a parameter tied; or not (null): with the property it had, else at
  // the value of what it was tied to, if it has one here)
  const setTie = (param: SetupParam, expression: string | null) => {
    const setting = settings.get(param.name)!;
    if (expression !== null) {
      if (setting.kind !== 'tied') untied.current.set(param.name, pieceToEdit(param) === null ? own[param.name] : properties[param.name]);
      set(param.name, expression);
    } else if (setting.kind !== 'tied') return;
    else if (untied.current.has(param.name)) {
      set(param.name, untied.current.get(param.name));
      untied.current.delete(param.name);
    } else {
      const values = tiedValues(setting.expression, properties, params.map(asParam));
      if (values.length || !(param.name in own)) set(param.name, withValues(undefined, asParam(param), values.length ? values : [param.default ?? 0]));
      else set(param.name, undefined);
    }
  };
  // (a flux scale solved from the data, or given its own values: the
  // properties it had here either way, for its way back)
  const kept = useRef({ solved: new Map<string, unknown>(), own: new Map<string, unknown>() });
  const setSolved = (param: SetupParam, solved: boolean) => {
    kept.current[solved ? 'own' : 'solved'].set(param.name, properties[param.name]);
    set(param.name, kept.current[solved ? 'solved' : 'own'].get(param.name) ?? (solved ? { solve: param.solve } : (param.default ?? 0)));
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
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      setSelected(order[Math.max(0, Math.min(order.length - 1, at + (event.key === 'ArrowDown' ? 1 : -1)))]);
    } else if (event.key === 'Enter') {
      event.preventDefault();
      setOpened(opened === current ? null : current);
    } else if (event.key === 'f' || event.key === 'F') {
      event.preventDefault();
      const setting = settings.get(current)!;
      setFree(params.find((p) => p.name === current)!, setting.kind !== 'free' || setting.held > 0);
    } else if (event.key === 't' || event.key === 'T') {
      event.preventDefault();
      setTying(current);
    } else if (/^[0-9.-]$/.test(event.key)) {
      list.current?.querySelector<HTMLInputElement>(`[data-name="${current}"] input.fp-value`)?.focus();
    } else if (event.key === 'Escape') setOpened(null);
  };

  return (
    <div className="gp fx-params">
      <p className="fx-params-count">{params.length ? countsText(params, [...settings.values()]) : 'None yet'}</p>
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
        {leftovers.length > 0 && <Leftovers keys={leftovers} properties={own} onRemove={(keys) => draft.edit((s) => keys.reduce((next, key) => withOwnProperty(next, key, undefined), s))} />}
        {groups.length === 0 && <p className="sh-note">{params.length ? 'None matches.' : 'The parameters show once the fit has galaxies and observations the library can set up.'}</p>}
        {groups.map((g) => (
          <div key={g.key} className="gp-group">
            <div className="fp-row fp-head">
              <span className="gp-ghead">
                {g.title}
                {g.sub && <span className="fx-ghead-sub">{g.sub}</span>}
              </span>
              <span>Value</span>
              <span title={takes.samples ? PRIOR_NOTE : undefined}>{takes.samples ? 'Prior min' : 'Min'}</span>
              <span title={takes.samples ? PRIOR_NOTE : undefined}>{takes.samples ? 'Prior max' : 'Max'}</span>
              <span>Free</span>
            </div>
            {g.params.map((p) => (
              <ProblemField key={p.name} path={pathOf(p)} label={p.title ?? p.name}>
                <div id={`fp-${p.name}`} data-name={p.name}>
                  <FitRow
                    param={{ ...asParam(p), solve: p.solve, step_scale: p.step_scale }}
                    setting={settings.get(p.name)!}
                    property={properties[p.name]}
                    path={pathOf(p)}
                    field={FIELD}
                    radii={radiiOf(p, galaxies)}
                    takes={takes}
                    defs={defs}
                    from={p.name in own ? 'this fit' : (sourceOf(p.source, setupFile)?.label ?? null)}
                    // (not the solve that it would have again)
                    onTakeOut={p.name in own && JSON.stringify(own[p.name]) !== JSON.stringify({ solve: p.solve }) ? () => set(p.name, undefined) : null}
                    open={opened === p.name}
                    onOpen={() => {
                      setSelected(p.name);
                      setOpened((o) => (o === p.name ? null : p.name));
                    }}
                    current={current === p.name}
                    onFree={(free) => setFree(p, free)}
                    onSet={(property) => set(p.name, property)}
                    onMove={(property) => move(p, property)}
                    onMoved={() => moved(p)}
                    ties={opened === p.name ? groupsOf(tieChoices(p, params, properties), setup, galaxies, defs) : []}
                    onTie={(expression) => setTie(p, expression)}
                    tying={tying === p.name}
                    onSolved={(solved) => setSolved(p, solved)}
                    onTied={(expression) => {
                      if (expression !== null) setTie(p, expression);
                      setTying(null);
                      list.current?.focus();
                    }}
                  />
                </div>
              </ProblemField>
            ))}
          </div>
        ))}
        {words.length === 0 && (
          <>
            <Written title="Derived" note="Values worked out of the parameters, by the file of the fit; its result has them" lines={Object.entries(derived).map(([name, expression]) => `${name} = ${expression}`)} />
            <Written title="Joint priors" note="Priors on several parameters at once, by the file of the fit" lines={jointPriors.map((prior) => jointPriorText(prior, defs))} />
          </>
        )}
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
          <span className="gp-kbd">T</span>tie
        </span>
        <span>
          <span className="gp-kbd">Enter</span>open
        </span>
      </div>
    </div>
  );
}

// What the file of a fit has beside the values of its parameters, a line
// each, as text (nothing without any)
function Written({ title, note, lines }: { title: string; note: string; lines: string[] }) {
  if (lines.length === 0) return null;
  return (
    <div className="gp-group fp-left">
      <span className="gp-ghead" title={note}>
        {title}
      </span>
      {lines.map((line) => (
        <p key={line} className="fp-written">
          {line}
        </p>
      ))}
    </div>
  );
}

// A joint prior as text: what it is of first (e.g. 'log10(c) - 0.9:
// Gaussian, mean 0, std 0.1')
function jointPriorText({ type, expr, ...options }: Options, defs: Defs | undefined): string {
  const text = priorText(titled(defs, 'joint_prior', String(type)).label, options);
  return expr === undefined ? text : `${String(expr)}: ${text}`;
}

// The values of the fit that no parameter takes, a row each: its name, its
// value, and its removal
function Leftovers({ keys, properties, onRemove }: { keys: string[]; properties: Options; onRemove: (keys: string[]) => void }) {
  return (
    <div className="gp-group fp-left">
      <div className="fp-left-head">
        <span className="gp-ghead">No longer in the model</span>
        {keys.length > 1 && <Button kind="small" onClick={() => onRemove(keys)}>Remove all</Button>}
      </div>
      {keys.map((key) => (
        <div key={key} className="fp-left-row">
          <span className="fp-left-name">{key}</span>
          <span className="fp-left-value">{settingText(settingOf(properties, { name: key, default: null }))}</span>
          <Button kind="small" onClick={() => onRemove([key])} title={`Take the value of ${key} out of this fit`}>
            Remove
          </Button>
        </div>
      ))}
    </div>
  );
}

// The path of the property of a parameter in the setup
function pathOf(param: SetupParam): Path {
  return ['params', 'properties', param.name];
}

// How many parameters of the fit are free, fixed, tied and solved, of
// their settings (those set otherwise, e.g. by elements apart, in none);
// of the free ones their values too, all of which are fitted, if some
// have several (e.g. one per ring)
export function countsText(params: SetupParam[], settings: Setting[] = params.map(settingOfParam)): string {
  const count = (kind: Setting['kind']) => settings.filter((setting) => setting.kind === kind).length;
  const [free, fixed, tied, solved] = [count('free'), count('fixed'), count('tied'), count('solved')];
  const values = settings.reduce((sum, setting, i) => sum + (setting.kind === 'free' ? params[i].size - setting.held : 0), 0);
  const freed = values === free ? `${values} free` : `${values} free values (${free} parameter${free === 1 ? '' : 's'})`;
  return [freed, `${fixed} fixed`, tied && `${tied} tied`, solved && `${solved} solved from the data`].filter(Boolean).join(' · ');
}

// The setting of a parameter of the fit, by its properties
function settingOfParam(param: SetupParam): Setting {
  return settingOf(param.properties, asParam(param));
}

// A parameter of the fit, as one of a galaxy (its owner relative to the
// galaxy that makes it), for the parts of the galaxy's rows
export function asParam(param: SetupParam): Param {
  return { ...param, owner: param.owner[0] === 'galaxies' ? param.owner.slice(2) : [] };
}

// Parameters by their groups, in the order of the first of each, with all
// of its own
function groupsOf(params: SetupParam[], setup: Options, galaxies: (Options | null)[], defs: Defs | undefined): Group[] {
  const groups = new Map<string, Group>();
  for (const p of params) {
    const g = groupOf(p, setup, galaxies, defs);
    const group = groups.get(g.key);
    if (group) group.params.push(p);
    else groups.set(g.key, { ...g, params: [p] });
  }
  return [...groups.values()];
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
