// The pictures of a fit (see Board): of a new run, its model at the start
// values against its data; of a run, its best fit. Of the observations of
// the fit, one is shown, chosen in the bar of the tools, as is a part of
// the model alone (a galaxy, or a component of one), which then goes beside
// the data. What is looked at (the view, the observation, the part, what
// is marked) stays as another run is shown, so that runs are compared by
// going from one to the other.
import { useState, type ReactNode } from 'react';
import { useSetupCurves } from '@/entities/fit/queries';
import type { FitRun } from '@/entities/fit/run';
import { componentName, componentsOf } from '@/entities/galaxy/components';
import { useDefs, useLibrary } from '@/entities/library/queries';
import { isSameSubject, useEvaluation, type Evaluated } from '@/entities/evaluation/queries';
import { titled, type Options } from '@/entities/library/schema';
import { useRunCurves } from '@/entities/run/queries';
import type { NamedValue } from '@/entities/run/values';
import { Board, type OwnView } from '@/features/board/Board';
import { CurvesView } from '@/features/board/views/CurvesView';
import { plotsOf, type CurvesOf } from '@/features/board/fitCurves';
import { kindOfType, type BoardModel } from '@/features/board/models';
import { useBoardState, type BoardState } from '@/features/board/state';
import type { AnyRun, FitCurves, RunModel, SetupDraft, SetupModel } from '@/shared/api/contract';
import type { LiveQueryResult } from '@/shared/api/live';
import type { Cell } from '@/shared/lib/csv';
import { readable, significant } from '@/shared/lib/format';
import { saveCsv } from '@/shared/lib/save';
import { useLastAnswer, type LastAnswer } from '@/shared/lib/useLast';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { Empty } from '@/shared/ui/state/Empty';
import { Failure } from '@/shared/ui/state/Note';
import { useProblemList } from '@/shared/ui/state/ProblemsProvider';
import { ToolMenu } from '@/shared/ui/view/ToolBar';
import type { PictureText } from '@/shared/ui/view/ViewTabs';
import { ProgressView } from './run/Live';
import { PosteriorView } from './run/Posterior';

// The colours of the model of a fit, and of a part of it alone
const MODEL = 'var(--cat1)';
const PART = 'var(--cat6)';

// What the boards of a fit show, the same of a new run and of each of its
// runs: the board; the observation (by its index), and of each, the part
// of the model alone (null: none); and what the curves are of
interface Look {
  observation: number;
  parts: Record<number, string | null>;
  curves: CurvesOf;
}

interface FitLook extends Look {
  board: BoardState;
  onBoard: (change: (state: BoardState) => BoardState) => void;
  onLook: (change: Partial<Look>) => void;
}

// The index of the observation shown, of so many
export const observationShown = ({ observation }: Pick<Look, 'observation'>, count: number) =>
  Math.min(observation, Math.max(0, count - 1));

export function useFitLook(): FitLook {
  const [board, onBoard] = useBoardState();
  const [look, setLook] = useState<Look>({
    observation: 0,
    parts: {},
    curves: { galaxy: 0, component: null },
  });
  return { ...look, board, onBoard, onLook: (change) => setLook((l) => ({ ...l, ...change })) };
}

// An observation of a fit: its name (null: the library labels it), and its
// type (null: not known yet)
interface FitObservation {
  name: string | null;
  type: string | null;
}

interface Shown {
  look: FitLook;
  // What is evaluated, through the observation shown (null: nothing yet)
  of: RunModel | SetupModel | null;
  evaluated: LiveQueryResult<Evaluated>;
  observations: FitObservation[];
  // What its model is called, and what is said of it
  model: string;
  about?: string;
  name: string;
  own: OwnView[];
  texts: PictureText[];
  exports?: MenuEntry[];
  // What shows without a picture (while none can be evaluated)
  empty: ReactNode;
}

function ObservedBoard({
  look,
  of,
  evaluated,
  observations,
  model,
  about,
  name,
  own,
  texts,
  exports,
  empty,
}: Shown) {
  const { board, onBoard, onLook, parts } = look;
  const count = Math.max(1, observations.length);
  const index = observationShown(look, count);
  // As last evaluated while a setup changes, or has a mistake, but not as
  // another observation or another run
  const { data: last, error } = useLastAnswer(evaluated);
  const shown = of && last && isSameSubject(last.of, of) ? last : undefined;
  const statistics = of && !error ? statisticsOf(last, of) : null;
  const label = (i: number) =>
    observations[i]?.name ?? statistics?.observations[i]?.label ?? `Observation ${i + 1}`;
  const chi2 = (i: number) => statistics?.observations[i]?.chi2_per_point ?? null;
  // (the part chosen, while the model has it)
  const part = shown?.parts.find((each) => each === parts[index]) ?? null;
  const ofPart = of && part !== null ? { ...of, part } : null;
  const evaluatedAlone = useEvaluation(ofPart);
  const alone = useLastAnswer(evaluatedAlone);
  const models: BoardModel[] = shown
    ? [
        {
          key: 'model',
          name: model,
          about,
          colour: MODEL,
          chi2: chi2(index),
          evaluated: shown,
        },
      ]
    : [];
  if (
    part !== null &&
    ofPart &&
    alone.data &&
    !alone.error &&
    isSameSubject(alone.data.of, ofPart)
  ) {
    models.push({
      key: 'part',
      name: part,
      about: 'alone',
      colour: PART,
      chi2: null,
      evaluated: alone.data,
      part: true,
    });
  }
  const defs = useDefs();
  const missed = shown && placementMiss(shown);
  return (
    <Board
      label="The pictures"
      kind={kindOfType(observations[index]?.type)}
      models={models}
      state={board}
      onState={onBoard}
      of={String(index)}
      name={[name, ...(count > 1 ? [label(index)] : [])].join('-')}
      first={
        <>
          {count > 1 && (
            <ToolMenu
              label="The observation"
              text={label(index)}
              entries={observations.map(({ type }, i) => ({
                label: label(i),
                description:
                  [
                    type && titled(defs, 'observation', type).label,
                    chi2(i) !== null && `χ²ᵣ ${significant(chi2(i)!, 4)}`,
                  ]
                    .filter(Boolean)
                    .join(', ') || undefined,
                current: i === index,
                onClick: () => onLook({ observation: i }),
              }))}
            />
          )}
          {(shown?.parts.length ?? 0) > 1 && (
            <ToolMenu
              label="A part of the model, beside the data"
              text={part ?? 'Whole model'}
              entries={[null, ...shown!.parts].map((each) => ({
                label: each ?? 'Whole model',
                current: each === part,
                onClick: () => onLook({ parts: { ...parts, [index]: each } }),
              }))}
            />
          )}
        </>
      }
      own={own}
      texts={texts}
      exports={exports}
      alerts={[
        ...(missed ? [missed] : []),
        // (of a new run they are among its warnings)
        ...(of?.kind === 'run' ? (shown?.problems ?? []) : []).map(({ message }) => message),
        ...(part !== null && alone.error ? [`${part} alone: ${alone.error.message}`] : []),
      ]}
      isBusy={evaluated.isFetching || evaluatedAlone.isFetching}
      isLate={evaluated.isLate || evaluatedAlone.isLate}
      lateness={shown && error ? error.message : undefined}
      empty={
        evaluated.error ? (
          <Failure>{evaluated.error.message}</Failure>
        ) : evaluated.isFetching ? (
          'Evaluating the model…'
        ) : (
          empty
        )
      }
    />
  );
}

// The statistics of a model, as it was evaluated through any of its
// observations: they are of them all (null: it was not)
function statisticsOf(evaluated: Evaluated | undefined, model: RunModel | SetupModel) {
  const of = evaluated?.of;
  return (of?.kind === 'run' || of?.kind === 'setup') &&
    isSameSubject({ ...of, observation: model.observation }, model)
    ? evaluated!.statistics
    : null;
}

// Why the model of an observation can be all but empty, if it is: the
// galaxy, at these values, outside its field or its channels (as the
// server places it)
function placementMiss({ placement, spectral_axis: axis }: Evaluated): string | null {
  if (placement?.is_in_field === false) return 'The centre of the galaxy is out of the field';
  const vsys = placement?.systemic_velocity ?? null;
  if (placement?.is_in_channels === false && vsys !== null && axis) {
    const ends = [Math.min(...axis.values), Math.max(...axis.values)];
    const range = `${ends.map((end) => readable(end, 4)).join(' to ')} km/s`;
    return `The systemic velocity, ${readable(vsys, 4)} km/s, is out of the channels (${range})`;
  }
  return null;
}

// ---------------------------------------------------------------------------
// The curves

// The curves of the galaxies of a fit (see plotsOf; galaxies: their
// options), of one galaxy or component at a time
function Curves({
  look,
  curves: { data: curves, error, isStale },
  galaxies,
  name,
}: {
  look: FitLook;
  curves: LastAnswer<FitCurves>;
  galaxies: Options[];
  name: string;
}) {
  const types = useLibrary().data?.component_types;
  const nameOf = (galaxy: number) =>
    typeof galaxies[galaxy]?.name === 'string' ? galaxies[galaxy].name : 'Whole galaxy';
  // (dust does not move)
  const partsOfGalaxy = (galaxy: number) => {
    const parts = componentsOf(galaxies[galaxy])
      .filter((c) => types?.[String(c.type)]?.role !== 'dust')
      .map((c, i) => componentName(c, i));
    return parts.length > 1 ? parts : [];
  };
  const choices = galaxies.flatMap((_, galaxy): CurvesOf[] => [
    { galaxy, component: null },
    ...partsOfGalaxy(galaxy).map((component) => ({ galaxy, component })),
  ]);
  const label = ({ galaxy, component }: CurvesOf) =>
    component === null
      ? nameOf(galaxy)
      : galaxies.length > 1
        ? `${nameOf(galaxy)}.${component}`
        : component;
  const chosen = choices.find(
    (of) => of.galaxy === look.curves.galaxy && of.component === look.curves.component,
  ) ?? { galaxy: 0, component: null };
  const options = galaxies[chosen.galaxy];
  return (
    <CurvesView
      plots={curves && options ? plotsOf(curves, chosen.component, options) : []}
      radius={curves?.radii ?? []}
      name={[name, 'curves', ...(choices.length > 1 ? [label(chosen)] : [])].join('-')}
      alerts={curves && error ? [error.message] : []}
      isStale={isStale}
      empty={
        error ? (
          <Failure>{error.message}</Failure>
        ) : curves ? (
          'No curves along the radius'
        ) : (
          'Reading the curves…'
        )
      }
    >
      {choices.length > 1 && (
        <ToolMenu
          label="What the curves are of"
          text={label(chosen)}
          entries={choices.map((of) => ({
            label: label(of),
            current: of === chosen,
            onClick: () => look.onLook({ curves: of }),
          }))}
        />
      )}
    </CurvesView>
  );
}

function DraftCurves({
  look,
  setup,
  galaxies,
  name,
}: {
  look: FitLook;
  setup: SetupDraft;
  galaxies: Options[];
  name: string;
}) {
  const curves = useLastAnswer(
    useSetupCurves({
      ...setup,
      galaxy: galaxies.length > look.curves.galaxy ? look.curves.galaxy : 0,
    }),
  );
  return <Curves look={look} curves={curves} galaxies={galaxies} name={name} />;
}

function RunCurves({
  look,
  run,
  galaxies,
  name,
}: {
  look: FitLook;
  run: AnyRun;
  galaxies: Options[];
  name: string;
}) {
  const [{ data, error }] = useRunCurves(
    [run],
    galaxies.length > look.curves.galaxy ? look.curves.galaxy : 0,
  );
  return (
    <Curves
      look={look}
      curves={{ data, error, isStale: error !== null }}
      galaxies={galaxies}
      name={name}
    />
  );
}

// ---------------------------------------------------------------------------
// What is shown

// The fit as a new run starts (galaxies: the options of its galaxies)
export interface DraftShown {
  // What is evaluated of it, through the observation shown (null: it has no
  // model, or that is not known yet)
  of: SetupModel | null;
  evaluated: LiveQueryResult<Evaluated>;
  observations: FitObservation[];
  galaxies: Options[];
  name: string;
  // Whether it is not known yet
  isReading: boolean;
  texts: PictureText[];
}

// A run of it (galaxies: those of its best fit; free: what it fitted), and
// what its table of values has
export interface RunShown {
  run: FitRun;
  galaxies: Options[];
  free: NamedValue[];
  name: string;
  texts: PictureText[];
  table: () => Cell[][];
}

// What shows of a recipe that the library cannot make a model of: why, as
// the list of its problems says it
function Unmade() {
  const error = useProblemList().find(({ problem }) => problem.severity === 'error');
  return error ? (
    <Failure>{[error.place, error.problem.message].filter(Boolean).join(': ')}</Failure>
  ) : (
    'No data or model yet'
  );
}

export function FitBoard({
  look,
  draft,
  shown,
}: {
  look: FitLook;
  draft: DraftShown;
  shown: RunShown | null;
}) {
  const isDone = shown !== null && shown.run.result !== null && shown.run.bestFit !== null;
  // (those of a run: until they are read, those of the fit, which its runs
  // share, so that the views stay as the runs are looked through)
  const observationsOfRun =
    isDone || shown?.run.isReading
      ? shown.run.observations.length
        ? shown.run.observations
        : draft.observations
      : [];
  const ofRun: RunModel | null = isDone
    ? {
        kind: 'run',
        run: shown.run.entry.run,
        observation: observationShown(look, observationsOfRun.length),
        part: null,
      }
    : null;
  const ran = useEvaluation(ofRun);
  if (shown === null) {
    const { of, evaluated, observations, galaxies, name, isReading, texts } = draft;
    return (
      <ObservedBoard
        look={look}
        of={of}
        evaluated={evaluated}
        observations={observations}
        model="Model"
        about="at the start values"
        name={name}
        own={
          of
            ? [
                {
                  value: 'curves',
                  label: 'Curves',
                  content: (
                    <DraftCurves
                      look={look}
                      setup={{ project: of.project, name: of.name, content: of.content }}
                      galaxies={galaxies}
                      name={name}
                    />
                  ),
                },
              ]
            : []
        }
        texts={texts}
        empty={
          isReading ? 'Reading the fit…' : galaxies.length > 0 ? <Unmade /> : 'No data or model yet'
        }
      />
    );
  }
  const { run, galaxies, free, name, texts, table } = shown;
  const isKnown = !run.isReading || observationsOfRun.some(({ type }) => type !== null);
  return (
    <ObservedBoard
      look={look}
      of={ofRun}
      evaluated={ran}
      observations={observationsOfRun}
      model="Best fit"
      name={name}
      own={
        run.isRunning
          ? [
              {
                value: 'progress',
                label: 'Progress',
                content: (
                  <ProgressView
                    reports={run.progress.points}
                    isQueued={run.entry.state === 'queued'}
                  />
                ),
              },
            ]
          : (isDone || run.isReading) && isKnown
            ? [
                {
                  value: 'curves',
                  label: 'Curves',
                  content: isDone ? (
                    <RunCurves look={look} run={run.entry} galaxies={galaxies} name={name} />
                  ) : (
                    <Empty>Reading the run…</Empty>
                  ),
                },
                ...('has_posterior' in run.entry && run.entry.has_posterior
                  ? [
                      {
                        value: 'posterior' as const,
                        label: 'Posterior',
                        content: <PosteriorView run={run.entry} free={free} />,
                      },
                    ]
                  : []),
              ]
            : []
      }
      texts={isKnown ? texts : []}
      exports={
        isDone
          ? [
              {
                label: 'Values as CSV',
                onClick: () => saveCsv(table(), `${name}-values`),
              },
            ]
          : []
      }
      empty={
        run.failed ? (
          <Failure>{run.failed}</Failure>
        ) : run.isReading ? (
          'Reading the run…'
        ) : (
          'No result'
        )
      }
    />
  );
}
