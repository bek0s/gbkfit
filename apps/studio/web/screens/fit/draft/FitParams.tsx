// The parameters of a new run, a tab of its sheet: one list, which the
// keyboard moves through, as the parameters of a galaxy (see the galaxy's
// Params): each a row (see FitRow: its value, its limits, whether the fit
// frees it; opened, its slider and its other options) grouped by what makes
// it (see groupsOf), under a head that stays in sight and names the columns.
// A search finds them by title or name. An edit is of the fit alone (see
// useParamEdits); a value of its own can go back to what the layers before
// give it. Values of the fit that no parameter takes any more (e.g. of a
// component since taken out of its galaxy) stand before the others, to be
// removed.
//
// Keys, the list focused: Up and Down move; a digit (or a minus) starts
// typing the value, Enter sets it; F frees or fixes it; T types an
// expression that it follows; Enter opens it (and closes it); Escape closes
// it; / finds.
import { useRef, useState } from 'react';
import { asParam, groupsOf, type SetupParam } from '@/entities/fit/groups';
import {
  layeredPieces,
  leftoverKeys,
  ownProperties,
  sourceOf,
  withOwnProperty,
  type Options,
} from '@/entities/fit/recipe';
import { radiiOf } from '@/entities/fit/resultValues';
import { isObject, titled, type Defs, type Path } from '@/entities/library/schema';
import { settingOf, tieChoices, withValues } from '@/entities/parameter/params';
import { usePieces } from '@/entities/piece/queries';
import { blockPath, useProject } from '@/entities/project/queries';
import type { EditedBlock } from '@/features/drafts/useEditedBlock';
import { useFreeOptions } from '@/features/options/fitterOptions';
import { Finder } from '@/features/parameters/ParamList';
import { searchOf } from '@/shared/lib/search';
import { Button } from '@/shared/ui/button/Button';
import { useRowList } from '@/shared/ui/hooks/useRowList';
import { Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { nameInPiece, pieceOf, piecesOf, useParamEdits } from './edits';
import { FitRow, priorText, settingText } from './FitParamRow';
import { useItemOptions } from './RecipeTab';

// The reach of the sliders of the lengths and positions of a fit that have
// no limits (arcsec): about the half-width of the field of an observation
// of a nearby galaxy
const FIELD = 120;

// What the limits are to a sampler
const PRIOR_NOTE =
  'The sampler takes every value between them as equally likely before the data, unless the parameter has a prior of its own';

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
  const edits = useParamEdits(setup, draft, params);
  const { properties, settings } = edits;
  const lenses = useItemOptions(project, setup, 'lenses');
  const [query, setQuery] = useState('');
  // (the row open, and the one whose expression is being typed)
  const [opened, setOpened] = useState<string | null>(null);
  const [tying, setTying] = useState<string | null>(null);
  const setupFile = path.slice(project.length + 1);
  const own = ownProperties(setup);
  const takes = useFreeOptions(project, setup.fitter, defs);
  const pieces = piecesOf(setup);
  const layered = layeredPieces(setup);
  const before = useValuesBefore(
    project,
    pieces.filter((piece) => valued.has(piece) && layered.has(piece)),
  );

  // (as the last description of the setup as it is has them)
  const leftover = useRef<string[]>([]);
  if (isDescribed) leftover.current = leftoverKeys(setup, params);
  const leftovers = leftover.current.filter((key) => key in own);

  const isFound = searchOf(query);
  const groups = groupsOf(
    params.filter((p) => isFound(`${p.title ?? ''} ${p.name}`)),
    setup,
    { galaxies, lenses },
    defs,
  );
  const order = groups.flatMap((g) => g.params.map((p) => p.name));

  // What the fit's own value of a parameter can go back to, and what does it
  // (null: to nothing): that of its galaxy, if this has one; else, also of
  // one that has none yet, its default, as a value of the fit's own (the
  // library takes none by itself); one that the fit solves from the data
  // would be solved again
  const takeOutOf = (param: SetupParam) => {
    const property = own[param.name];
    if (
      property !== undefined &&
      JSON.stringify(property) === JSON.stringify({ solve: param.solve })
    )
      return null;
    const piece = pieceOf(setup, param);
    const given = piece === null ? undefined : before[piece]?.[nameInPiece(param)];
    if (given !== undefined && property === undefined) return null;
    if (given !== undefined)
      return {
        text: `Use ${settingText(settingOf({ [param.name]: given }, param))} of ${piece}`,
        onClick: () => edits.set(param, undefined),
      };
    if (param.default === null) return null;
    const next = withValues(typeof property === 'string' ? undefined : property, asParam(param), [
      param.default,
    ]);
    return JSON.stringify(next) === JSON.stringify(property)
      ? null
      : { text: `Use its default, ${param.default}`, onClick: () => edits.set(param, next) };
  };

  const toggle = (name: string) => setOpened((was) => (was === name ? null : name));
  const rows = useRowList(order, (event, name) => {
    const key = event.key.toLowerCase();
    if (key === 'escape') setOpened(null);
    if (key !== 'enter' && key !== 'f' && key !== 't') return;
    event.preventDefault();
    if (key === 'enter') toggle(name);
    else if (key === 't') setTying(name);
    else {
      const setting = settings.get(name)!;
      edits.setFree(
        params.find((p) => p.name === name)!,
        setting.kind !== 'free' || setting.held > 0,
      );
    }
  });

  return (
    <div className="fit-params">
      <Finder query={query} onQuery={setQuery} onLeave={rows.focus} />
      <ProblemField path={['params']} label="The parameters">
        <div
          className="gp-list"
          // oxlint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- the arrow keys walk its rows, which hold controls
          tabIndex={0}
          {...rows.listProps}
          aria-label="The parameters"
          aria-activedescendant={rows.current ? `fit-${rows.current}` : undefined}
        >
          {leftovers.length > 0 && (
            <Leftovers
              keys={leftovers}
              properties={own}
              onRemove={(keys) =>
                draft.edit((s) =>
                  keys.reduce((next, key) => withOwnProperty(next, key, undefined), s),
                )
              }
            />
          )}
          {groups.length === 0 && (
            <Note className="fit-nothing">
              {params.length
                ? 'None found'
                : isReading
                  ? 'Reading the parameters…'
                  : 'No parameters yet'}
            </Note>
          )}
          {groups.map((g) => (
            <section key={g.key} className="fit-params-group">
              <h2 className="fit-params-head">
                <span>
                  <b>{g.title}</b> {g.sub}
                </span>
                <span>Value</span>
                <span title={takes.samples ? PRIOR_NOTE : undefined}>
                  {takes.samples ? 'Prior min' : 'Min'}
                </span>
                <span title={takes.samples ? PRIOR_NOTE : undefined}>
                  {takes.samples ? 'max' : 'Max'}
                </span>
                <span>Free</span>
              </h2>
              {g.params.map((p) => (
                <ProblemField key={p.name} path={pathOf(p)} label={p.title ?? p.name}>
                  <div id={`fit-${p.name}`} data-name={p.name}>
                    <FitRow
                      param={{ ...asParam(p), solve: p.solve, step_scale: p.step_scale }}
                      setting={settings.get(p.name)!}
                      property={properties[p.name]}
                      path={pathOf(p)}
                      field={FIELD}
                      radii={radiiOf(p, galaxies)}
                      takes={takes}
                      defs={defs}
                      from={
                        p.name in own ? 'this fit' : (sourceOf(p.source, setupFile)?.label ?? null)
                      }
                      takeOut={takeOutOf(p)}
                      open={opened === p.name}
                      onOpen={() => toggle(p.name)}
                      current={rows.current === p.name}
                      onFree={(free) => edits.setFree(p, free)}
                      onSet={(property) => edits.set(p, property)}
                      ties={
                        opened === p.name
                          ? groupsOf(
                              tieChoices(p, params, properties),
                              setup,
                              { galaxies, lenses },
                              defs,
                            )
                          : []
                      }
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
          {query.trim() === '' && (
            <>
              <Written
                title="Derived"
                note="Values worked out of the parameters, by the file of the fit; its result has them"
                lines={Object.entries(derived).map(
                  ([name, expression]) => `${name} = ${expression}`,
                )}
              />
              <Written
                title="Joint priors"
                note="Priors on several parameters at once, by the file of the fit"
                lines={jointPriors.map((prior) => jointPriorText(prior, defs))}
              />
            </>
          )}
        </div>
      </ProblemField>
    </div>
  );
}

// The values that pieces of a project have in their own names
// (params/<piece>), by piece
function useValuesBefore(project: string, pieces: string[]): Record<string, Options> {
  const info = useProject(project).data;
  const files = usePieces(pieces.map((piece) => blockPath(project, info, 'params', piece)));
  return Object.fromEntries(
    files.flatMap((file, i) =>
      isObject(file) && isObject(file.properties) ? [[pieces[i], file.properties]] : [],
    ),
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
function Leftovers({
  keys,
  properties,
  onRemove,
}: {
  keys: string[];
  properties: Options;
  onRemove: (keys: string[]) => void;
}) {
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
