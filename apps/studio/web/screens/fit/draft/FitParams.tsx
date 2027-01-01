// The parameters of a new run, a tab of its sheet. Each parameter has a row (see FitRow). The rows
// are grouped by the part of the model that they belong to (see groupsOf). The head of a group
// stays in sight and names the columns. The search finds parameters by title or name.
//
// An edit changes only the fit (see useParamEdits). A value that the fit sets can go back to that
// of the piece, or to its default. The fit can still have values that no parameter takes any more,
// e.g. of a component that was taken out of its galaxy. They come first, so that they can be
// removed.
//
// The list has the same keys as that of a galaxy (see Params there). Up and Down change the row. A
// digit or a minus starts to type its value, and Enter sets it. F frees or fixes the parameter. T
// starts to type an expression that it follows. Enter opens or closes the row, and Escape closes
// it. / goes to the search.
import clsx from 'clsx';
import { useRef, useState } from 'react';
import { asParam, groupsOf, type SetupParam } from '@/entities/fit/groups';
import {
  layeredPieces,
  leftoverKeys,
  ownProperties,
  layerSource,
  withOwnProperty,
} from '@/entities/fit/recipe/layers';
import { wayBackOf } from '@/entities/fit/recipe/wayBack';
import { useItemOptions } from '@/entities/fit/useItemOptions';
import { titled, type Defs } from '@/entities/library/schema';
import { settingOf } from '@/entities/parameter/setting';
import { tieChoices } from '@/entities/parameter/ties';
import { usePieces } from '@/entities/piece/queries';
import type { EditedPiece } from '@/features/drafts/useEditedPiece';
import { useFreeOptions } from '@/features/options/fitterOptions';
import { Finder } from '@/features/parameters/Finder';
import { isObject, type Options, type Path } from '@/shared/lib/options';
import { searchOf } from '@/shared/lib/search';
import { Button } from '@/shared/ui/button/Button';
import { useRowList } from '@/shared/ui/hooks/useRowList';
import { RowList, RowOfList } from '@/shared/ui/list/RowList';
import { Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { nameInPiece, pieceOfParam, piecesOfSetup, useParamEdits } from './edits';
import styles from './FitParams.module.css';
import { FitRow } from './param/FitRow';
import { priorText, fitSettingText } from './param/words';

// The half-width of the field in arcsec that the sliders use while no field of the observations is
// known. It is about that of a nearby galaxy. Lengths and positions without limits have sliders
// that go this far.
const FIELD = 120;

// What the limits mean for a sampler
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
  reach,
  derived = {},
  jointPriors = [],
  defs,
}: {
  project: string;
  path: string;
  setup: Options;
  draft: EditedPiece;
  params: SetupParam[];
  // Whether the parameters are those of the setup and its pieces as they are now. If not, they are
  // those of before the last change.
  isDescribed: boolean;
  // Whether the parameters are not known yet
  isReading: boolean;
  // The pieces that have saved values, in params/<piece>
  valued: Set<string>;
  // The options of each galaxy of the fit, in the same order. Null while they are read.
  galaxies: (Options | null)[];
  // How far the fields of the observations reach, in arcsec. Null if it is not known.
  reach: number | null;
  // What else the file has, which is shown as text: the expressions of the derived values by their
  // names, and the priors on several parameters
  derived?: Record<string, string>;
  jointPriors?: Options[];
  defs: Defs | undefined;
}) {
  const edits = useParamEdits(setup, draft, params);
  const { properties, settings } = edits;
  const lenses = useItemOptions(project, setup, 'lenses');
  const [query, setQuery] = useState('');
  // The parameter whose row is open, and the one whose expression is being typed
  const [opened, setOpened] = useState<string | null>(null);
  const [tying, setTying] = useState<string | null>(null);
  const setupFile = path.slice(project.length + 1);
  const own = ownProperties(setup);
  const takes = useFreeOptions(project, setup.fitter, defs);
  const pieces = piecesOfSetup(setup);
  const layered = layeredPieces(setup);
  const before = useValuesBefore(
    project,
    pieces.filter((piece) => valued.has(piece) && layered.has(piece)),
  );

  // The values that no parameter takes. They are known only when the description is of the setup as
  // it is now, so the last ones are kept until then.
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

  // The property of a parameter from its galaxy or lens. Undefined if there is none.
  const ofPiece = (param: SetupParam) => {
    const piece = pieceOfParam(setup, param);
    return piece === null ? undefined : before[piece]?.[nameInPiece(param)];
  };

  // The button that takes the value of the fit out again, and what the parameter then goes back to.
  // Null if there is nothing to go back to.
  const takeOutOf = (param: SetupParam) => {
    const back = wayBackOf(param, own[param.name], ofPiece(param));
    if (back === null) return null;
    const { to, property } = back;
    return to === 'piece'
      ? {
          text: `Use ${fitSettingText(settingOf({ [param.name]: property }, param))} of ${pieceOfParam(setup, param)}`,
          onClick: () => edits.set(param, undefined),
        }
      : { text: `Use its default, ${param.default}`, onClick: () => edits.set(param, property) };
  };

  const toggle = (name: string) => setOpened((was) => (was === name ? null : name));
  const rows = useRowList(order, (event, name) => {
    const key = event.key.toLowerCase();
    const isClosing = key === 'escape' && opened !== null;
    if (!isClosing && key !== 'enter' && key !== 'f' && key !== 't') return;
    event.preventDefault();
    if (isClosing) setOpened(null);
    else if (key === 'enter') toggle(name);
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
    <div className={styles.params}>
      <Finder query={query} onQuery={setQuery} onLeave={rows.focus} />
      <ProblemField path={['params']} label="The parameters">
        <RowList label="The parameters" rows={rows}>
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
            <Note className={styles.nothing}>
              {params.length
                ? 'None found'
                : isReading
                  ? 'Reading the parameters…'
                  : 'No parameters yet'}
            </Note>
          )}
          {groups.map((g) => (
            <section key={g.key} className={styles.group}>
              <h2 className={styles.head}>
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
                  <RowOfList name={p.name}>
                    <FitRow
                      param={{ ...asParam(p), solve: p.solve, step_scale: p.step_scale }}
                      setting={settings.get(p.name)!}
                      property={properties[p.name]}
                      path={pathOf(p)}
                      field={reach ?? FIELD}
                      radii={p.radii}
                      takes={takes}
                      defs={defs}
                      from={
                        p.name in own
                          ? 'this fit'
                          : (layerSource(p.layer, setupFile)?.label ?? null)
                      }
                      takeOut={takeOutOf(p)}
                      isOpen={opened === p.name}
                      onOpen={() => toggle(p.name)}
                      isCurrent={rows.current === p.name}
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
                      onSolved={(solved) => edits.setSolved(p, solved, ofPiece(p))}
                    />
                  </RowOfList>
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
        </RowList>
      </ProblemField>
    </div>
  );
}

// The saved values of the pieces of a project (params/<piece>), by piece. The names in them are
// those that the piece uses.
function useValuesBefore(project: string, pieces: string[]): Record<string, Options> {
  const params = usePieces(project, 'params', pieces);
  return Object.fromEntries(
    params.flatMap((piece) =>
      isObject(piece?.content.properties) ? [[piece.name, piece.content.properties]] : [],
    ),
  );
}

// What else the file of a fit has besides the values of its parameters, as lines of text
function Written({ title, note, lines }: { title: string; note: string; lines: string[] }) {
  if (lines.length === 0) return null;
  return (
    <section className={styles.group}>
      <h2 className={styles.head} title={note}>
        <b>{title}</b>
      </h2>
      {lines.map((line) => (
        <p key={line} className={styles.written}>
          {line}
        </p>
      ))}
    </section>
  );
}

// A joint prior as text. It starts with the expression that the prior is on, e.g. 'log10(c) - 0.9:
// Gaussian, mean 0, std 0.1'.
function jointPriorText({ type, expr, ...options }: Options, defs: Defs | undefined): string {
  const text = priorText(titled(defs, 'joint_prior', String(type)).label, options);
  return expr === undefined ? text : `${String(expr)}: ${text}`;
}

// The values of the fit that no parameter takes. Each has a row with its name, its value and a
// button that removes it.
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
    <section className={clsx(styles.group, styles.left)}>
      <h2 className={styles.head}>
        <b>No longer in the model</b>
        {keys.length > 1 && (
          <Button kind="small" onClick={() => onRemove(keys)}>
            Remove all
          </Button>
        )}
      </h2>
      {keys.map((key) => (
        <p key={key} className={styles.written}>
          <span>{key}</span>
          <span>{fitSettingText(settingOf(properties, { name: key, default: null }))}</span>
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
