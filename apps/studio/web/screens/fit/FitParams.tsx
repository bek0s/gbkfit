// The parameters of a new run, a tab of its sheet: one list, which the
// keyboard moves through, as the parameters of a galaxy (see the galaxy's
// Params): each a row (see FitRow: its value, its limits, whether the fit
// frees it; opened, its slider and its other options) grouped by what makes
// it (see groupsOf), under a head that stays in sight and names the columns.
// A search finds them by title or name, and a menu beside it says where the
// edits go (see useParamEdits). A value of the fit's own can go back to what
// the layers before give it. Values of the fit that no parameter takes any
// more (e.g. of a component since taken out of its galaxy) stand before the
// others, to be removed.
//
// Keys, the list focused: Up and Down move; a digit (or a minus) starts
// typing the value, Enter sets it; F frees or fixes it; T types an
// expression that it follows; Enter opens it (and closes it); Escape closes
// it; / finds.
import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import { blockPath, usePieces, useProject } from '../../api/queries';
import { Finder, Keys } from '../../components/ParamList';
import { settingOf, tieChoices, withValues } from '../../components/params';
import { ProblemField } from '../../components/Problems';
import { isObject, titled, type Defs, type Path } from '../../components/schema';
import { Button, Caret } from '../../components/ui/basics';
import { DropMenu } from '../../components/ui/overlays';
import { isShortcut } from '../../components/useStepKeys';
import type { EditedBlock } from '../editing';
import { nameInPiece, pieceOf, piecesOf, useParamEdits, type EditsTo } from './edits';
import { FitRow, priorText, settingText } from './FitRow';
import { useFreeOptions } from './fitter';
import { asParam, groupsOf } from './groups';
import { useItemOptions, type SetupParam } from './Recipe';
import { layeredPieces, leftoverKeys, ownProperties, sourceOf, withOwnProperty, type Options } from './recipe';
import { radiiOf } from './resultValues';

// The reach of the sliders of the lengths and positions of a fit that have
// no limits (arcsec): about the half-width of the field of an observation
// of a nearby galaxy
const FIELD = 120;

// What the limits are to a sampler
const PRIOR_NOTE = 'The sampler takes every value between them as equally likely before the data, unless the parameter has a prior of its own';

export function FitParams({
  project,
  path,
  setup,
  draft,
  params,
  isDescribed,
  isReading,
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
  // Whether they are those of the setup as it is, its pieces too (else as
  // it was before)
  isDescribed: boolean;
  // Whether they are not known yet
  isReading: boolean;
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
  const [to, setTo] = useState<EditsTo>('fit');
  const edits = useParamEdits({ project, setup, draft, params, isDescribed, to });
  const { properties, settings } = edits;
  const lenses = useItemOptions(project, setup, 'lenses');
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState<string | null>(null);
  // (the row open, and the one whose expression is being typed)
  const [opened, setOpened] = useState<string | null>(null);
  const [tying, setTying] = useState<string | null>(null);
  const list = useRef<HTMLDivElement>(null);
  const setupFile = path.slice(project.length + 1);
  const own = ownProperties(setup);
  const takes = useFreeOptions(project, setup.fitter, defs);
  const pieces = piecesOf(setup);
  const layered = layeredPieces(setup);
  const before = useValuesBefore(project, pieces.filter((piece) => valued.has(piece) && layered.has(piece)));

  // (as the last description of the setup as it is has them)
  const leftover = useRef<string[]>([]);
  if (isDescribed) leftover.current = leftoverKeys(setup, params);
  const leftovers = leftover.current.filter((key) => key in own);

  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const groups = groupsOf(params.filter((p) => words.every((w) => `${p.title ?? ''} ${p.name}`.toLowerCase().includes(w))), setup, { galaxies, lenses }, defs);
  const order = groups.flatMap((g) => g.params.map((p) => p.name));
  const current = selected !== null && order.includes(selected) ? selected : null;
  useEffect(() => {
    if (current) list.current?.querySelector(`[data-name="${current}"]`)?.scrollIntoView({ block: 'nearest' });
  }, [current]);

  // What the fit's own value of a parameter can go back to, and what does it
  // (null: to nothing): that of its galaxy, if this has one; else, also of
  // one that has none yet, its default, as a value of the fit's own (the
  // library takes none by itself); one that the fit solves from the data
  // would be solved again
  const takeOutOf = (param: SetupParam) => {
    const property = own[param.name];
    if (property !== undefined && JSON.stringify(property) === JSON.stringify({ solve: param.solve })) return null;
    const piece = pieceOf(setup, param);
    const given = piece === null ? undefined : before[piece]?.[nameInPiece(param)];
    if (given !== undefined && property === undefined) return null;
    if (given !== undefined) return { text: `Use ${settingText(settingOf({ [param.name]: given }, param))} of ${piece}`, onClick: () => edits.set(param, undefined) };
    if (param.default === null) return null;
    const next = withValues(typeof property === 'string' ? undefined : property, asParam(param), [param.default]);
    return JSON.stringify(next) === JSON.stringify(property) ? null : { text: `Use its default, ${param.default}`, onClick: () => edits.set(param, next) };
  };

  const toggle = (name: string) => setOpened((was) => (was === name ? null : name));
  const typeIn = (name: string) => list.current?.querySelector<HTMLInputElement>(`[data-name="${name}"] input.sh-num`)?.focus();
  const onKey = (event: KeyboardEvent<HTMLDivElement>) => {
    // (a value typed in a row, set or left: the keys to the list again)
    if (event.target !== list.current) {
      if ((event.key === 'Enter' || event.key === 'Escape') && (event.target as HTMLElement).matches('input.sh-num')) requestAnimationFrame(() => list.current?.focus());
      return;
    }
    if (isShortcut(event)) return;
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    const key = event.key.toLowerCase();
    if (step !== undefined) {
      event.preventDefault();
      const next = current === null ? 0 : order.indexOf(current) + step;
      setSelected(order[Math.max(0, Math.min(order.length - 1, next))] ?? null);
    } else if (current === null) return;
    else if (event.key === 'Enter') {
      event.preventDefault();
      toggle(current);
    } else if (key === 'f') {
      event.preventDefault();
      const setting = settings.get(current)!;
      edits.setFree(params.find((p) => p.name === current)!, setting.kind !== 'free' || setting.held > 0);
    } else if (key === 't') {
      event.preventDefault();
      setTying(current);
    } else if (/^[0-9.-]$/.test(event.key)) typeIn(current);
    else if (event.key === 'Escape') setOpened(null);
  };

  return (
    <div className="fit-params">
      <Finder query={query} onQuery={setQuery} onLeave={() => list.current?.focus()}>
        {pieces.length > 0 && <EditsMenu to={to} piece={pieces.length === 1 ? pieces[0] : 'their galaxies'} onChange={setTo} />}
      </Finder>
      <ProblemField path={['params']} label="The parameters">
        <div
          className="gp-list"
          ref={list}
          tabIndex={0}
          onKeyDown={onKey}
          // (a click on a row, but on what takes the keys itself, gives them
          // to the list, at that row)
          onClick={(event) => {
            const target = event.target as HTMLElement;
            const row = target.closest<HTMLElement>('[data-name]');
            if (row) setSelected(row.dataset.name!);
            if (list.current?.contains(target) && !target.closest('input, button, textarea')) list.current.focus();
          }}
          aria-label="The parameters"
          aria-activedescendant={current ? `fit-${current}` : undefined}
        >
          {leftovers.length > 0 && <Leftovers keys={leftovers} properties={own} onRemove={(keys) => draft.edit((s) => keys.reduce((next, key) => withOwnProperty(next, key, undefined), s))} />}
          {groups.length === 0 && <p className="note fit-nothing">{params.length ? 'None found' : isReading ? 'Reading the parameters…' : 'No parameters yet'}</p>}
          {groups.map((g) => (
            <section key={g.key} className="fit-params-group">
              <h2 className="fit-params-head">
                <span>
                  <b>{g.title}</b> {g.sub}
                </span>
                <span>Value</span>
                <span title={takes.samples ? PRIOR_NOTE : undefined}>{takes.samples ? 'Prior min' : 'Min'}</span>
                <span title={takes.samples ? PRIOR_NOTE : undefined}>{takes.samples ? 'max' : 'Max'}</span>
                <span>Free</span>
              </h2>
              {g.params.map((p) => (
                <ProblemField key={p.name} path={pathOf(p)} label={p.title ?? p.name}>
                  <div id={`fit-${p.name}`} data-name={p.name}>
                    <FitRow
                      param={{ ...asParam(p), solve: p.solve, step_scale: p.step_scale }}
                      setting={settings.get(p.name)!}
                      property={properties[p.name]}
                      settled={edits.isWritten(p)}
                      path={pathOf(p)}
                      field={FIELD}
                      radii={radiiOf(p, galaxies)}
                      takes={takes}
                      defs={defs}
                      from={p.name in own ? 'this fit' : (sourceOf(p.source, setupFile)?.label ?? null)}
                      takeOut={takeOutOf(p)}
                      open={opened === p.name}
                      onOpen={() => toggle(p.name)}
                      current={current === p.name}
                      onFree={(free) => edits.setFree(p, free)}
                      onSet={(property) => edits.set(p, property)}
                      onMove={(property) => edits.move(p, property)}
                      onMoved={() => edits.moved(p)}
                      ties={opened === p.name ? groupsOf(tieChoices(p, params, properties), setup, { galaxies, lenses }, defs) : []}
                      onTie={(expression) => edits.setTie(p, expression)}
                      isTying={tying === p.name}
                      onTying={(isTying) => setTying(isTying ? p.name : null)}
                      onSolved={(solved) => edits.setSolved(p, solved)}
                    />
                  </div>
                </ProblemField>
              ))}
            </section>
          ))}
          {words.length === 0 && (
            <>
              <Written title="Derived" note="Values worked out of the parameters, by the file of the fit; its result has them" lines={Object.entries(derived).map(([name, expression]) => `${name} = ${expression}`)} />
              <Written title="Joint priors" note="Priors on several parameters at once, by the file of the fit" lines={jointPriors.map((prior) => jointPriorText(prior, defs))} />
            </>
          )}
        </div>
      </ProblemField>
      {edits.error && <p className="error fit-nothing">{edits.error}</p>}
      {params.length > 0 && (
        <div className="gp-foot">
          <p className="gp-keys">
            <Keys keys={['↑', '↓']}>move</Keys>
            <Keys keys={['0–9']}>type the value</Keys>
            <Keys keys={['T']}>type an expression</Keys>
            <Keys keys={['F']}>free or fix</Keys>
            <Keys keys={['Enter']}>open</Keys>
          </p>
        </div>
      )}
    </div>
  );
}

// Where the edits of the parameters go: to the fit alone, or to the values
// of its galaxy, for every fit that uses it
function EditsMenu({ to, piece, onChange }: { to: EditsTo; piece: string; onChange: (to: EditsTo) => void }) {
  return (
    <DropMenu
      label="Where the edits go"
      at="end"
      width={240}
      entries={[
        { label: 'This fit', description: 'Only here', current: to === 'fit', onClick: () => onChange('fit') },
        { label: piece, description: 'In every fit that uses it', current: to === 'pieces', onClick: () => onChange('pieces') },
      ]}
      target={
        <button type="button" className="fit-edits">
          Edits go to <b>{to === 'fit' ? 'this fit' : piece}</b>
          <Caret />
        </button>
      }
    />
  );
}

// The values that pieces of a project have in their own names
// (params/<piece>), by piece
function useValuesBefore(project: string, pieces: string[]): Record<string, Options> {
  const info = useProject(project).data;
  const files = usePieces(pieces.map((piece) => blockPath(project, info, 'params', piece)));
  return Object.fromEntries(
    files.flatMap((file, i) => (isObject(file) && isObject(file.properties) ? [[pieces[i], file.properties]] : [])),
  );
}

// What the file of a fit has beside the values of its parameters, a line
// each, as text (nothing without any)
function Written({ title, note, lines }: { title: string; note: string; lines: string[] }) {
  if (lines.length === 0) return null;
  return (
    <section className="fit-params-group">
      <h2 className="fit-params-head" title={note}>
        <b>{title}</b>
      </h2>
      {lines.map((line) => (
        <p key={line} className="fit-written">
          {line}
        </p>
      ))}
    </section>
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
    <section className="fit-params-group fit-left">
      <h2 className="fit-params-head">
        <b>No longer in the model</b>
        {keys.length > 1 && (
          <Button kind="small" onClick={() => onRemove(keys)}>
            Remove all
          </Button>
        )}
      </h2>
      {keys.map((key) => (
        <p key={key} className="fit-written">
          <span>{key}</span>
          <span>{settingText(settingOf(properties, { name: key, default: null }))}</span>
          <Button kind="small" onClick={() => onRemove([key])}>
            Remove
          </Button>
        </p>
      ))}
    </section>
  );
}

// The path of the property of a parameter in the setup
function pathOf(param: SetupParam): Path {
  return ['params', 'properties', param.name];
}
