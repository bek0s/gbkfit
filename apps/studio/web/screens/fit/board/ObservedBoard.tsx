import type { ReactNode } from 'react';
import { isSameSubject, useEvaluation, type Evaluated } from '@/entities/evaluation/queries';
import type { SetupParam } from '@/entities/fit/groups';
import { useDefs } from '@/entities/library/queries';
import { titled } from '@/entities/library/schema';
import { errorText } from '@/entities/parameter/errorText';
import { Board, type OwnView } from '@/features/board/Board';
import { boardKindOfType, type BoardModel } from '@/features/board/models';
import type { RunModel, SetupModel } from '@/shared/api/contract';
import type { LiveQueryResult } from '@/shared/api/live';
import { significant } from '@/shared/lib/format';
import { useLastAnswer } from '@/shared/lib/useLast';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { Failure } from '@/shared/ui/state/Note';
import { ToolMenu } from '@/shared/ui/view/ToolBar';
import type { PictureText } from '@/shared/ui/view/ViewTabs';
import { observationShown, type FitLook } from './look';
import { placementWarning } from './placementWarning';

// The colours of the model of a fit, and of a part of it alone
const MODEL = 'var(--cat1)';
const PART = 'var(--cat6)';

export interface FitObservation {
  // Null: the library labels it
  name: string | null;
  // Null: not known yet
  type: string | null;
}

// What the board of a fit shows, of a new run or of one that ran
export interface Pictured {
  // What is evaluated, through the observation shown; null: nothing yet
  of: RunModel | SetupModel | null;
  evaluated: LiveQueryResult<Evaluated>;
  observations: FitObservation[];
  // Its parameters, of a new run, whose values can be wrong
  params?: SetupParam[];
  // What its model is called, and what is said of it
  model: string;
  about?: string;
  // What its files are named after
  name: string;
  own: OwnView[];
  texts: PictureText[];
  exports?: MenuEntry[];
  // What shows in place of the pictures while nothing can be evaluated
  empty: ReactNode;
}

// The model of a fit against its data (see Board), through one of its observations; and, beside
// them, a part of the model alone, a galaxy or a component of one. Both are chosen in the bar.
export function ObservedBoard({
  look,
  of,
  evaluated,
  observations,
  params = [],
  model,
  about,
  name,
  own,
  texts,
  exports,
  empty,
}: Pictured & { look: FitLook }) {
  const defs = useDefs();
  const count = Math.max(1, observations.length);
  const index = observationShown(look, count);
  // The last evaluated, as the setup changes or has a mistake, but not that of another
  // observation or of another run
  const { data: last, error } = useLastAnswer(evaluated);
  const shown = of && last && isSameSubject(last.of, of) ? last : undefined;
  const statistics = of && !error ? statisticsOf(last, of) : null;
  const label = (i: number) =>
    observations[i]?.name ?? statistics?.observations[i]?.label ?? `Observation ${i + 1}`;
  const chi2 = (i: number) => statistics?.observations[i]?.chi2_per_point ?? null;

  // The part chosen, while the model has it
  const part = shown?.parts.find((each) => each === look.parts[index]) ?? null;
  const ofPart = of && part !== null ? { ...of, part } : null;
  const evaluatedAlone = useEvaluation(ofPart);
  const alone = useLastAnswer(evaluatedAlone);
  const isAloneShown = ofPart && alone.data && !alone.error && isSameSubject(alone.data.of, ofPart);

  const models: BoardModel[] = [];
  if (shown)
    models.push({
      key: 'model',
      name: model,
      about,
      colour: MODEL,
      chi2: chi2(index),
      evaluated: shown,
    });
  if (isAloneShown)
    models.push({
      key: 'part',
      name: ofPart.part,
      about: 'alone',
      colour: PART,
      chi2: null,
      evaluated: alone.data!,
      part: true,
    });

  const placement = shown && placementWarning(shown);
  return (
    <Board
      label="The pictures"
      kind={boardKindOfType(observations[index]?.type)}
      models={models}
      state={look.board}
      onState={look.onBoard}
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
                onClick: () => look.onLook({ observationIndex: i }),
              }))}
            />
          )}
          {shown && shown.parts.length > 1 && (
            <ToolMenu
              label="A part of the model, beside the data"
              text={part ?? 'Whole model'}
              entries={[null, ...shown.parts].map((each) => ({
                label: each ?? 'Whole model',
                current: each === part,
                onClick: () => look.onLook({ parts: { ...look.parts, [index]: each } }),
              }))}
            />
          )}
        </>
      }
      own={own}
      texts={texts}
      exports={exports}
      alerts={[
        ...(placement ? [placement] : []),
        // Those of a new run are among its warnings
        ...(of?.kind === 'run' ? (shown?.problems ?? []) : []).map(({ message }) => message),
        ...(part !== null && alone.error
          ? [`${part} alone: ${errorText(alone.error, params)}`]
          : []),
      ]}
      isBusy={evaluated.isFetching || evaluatedAlone.isFetching}
      isLate={evaluated.isLate || evaluatedAlone.isLate}
      lateness={shown && error ? errorText(error, params) : undefined}
      empty={
        evaluated.error ? (
          <Failure>{errorText(evaluated.error, params)}</Failure>
        ) : evaluated.isFetching ? (
          'Evaluating the model…'
        ) : (
          empty
        )
      }
    />
  );
}

// The statistics of a model, as it was evaluated through any of its observations: they are of
// them all. Null: it was not.
function statisticsOf(evaluated: Evaluated | undefined, model: RunModel | SetupModel) {
  const of = evaluated?.of;
  return (of?.kind === 'run' || of?.kind === 'setup') &&
    isSameSubject({ ...of, observation_index: model.observation_index }, model)
    ? evaluated!.statistics
    : null;
}
