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

// The colours of the model of a fit and of a part of the model
const MODEL = 'var(--cat1)';
const PART = 'var(--cat6)';

export interface FitObservation {
  // Null if it has no name. The board then uses the label that the library gives it.
  name: string | null;
  // Null if it is not known yet
  type: string | null;
}

// What the board of a fit shows, of a new run or of a run that exists
export interface Pictured {
  // The model that is evaluated, with the observation that is shown. Null if there is nothing to
  // evaluate yet.
  of: RunModel | SetupModel | null;
  evaluated: LiveQueryResult<Evaluated>;
  observations: FitObservation[];
  // The parameters of a new run. Their titles are used in the errors, as the values can be wrong.
  params?: SetupParam[];
  // The name of the model, and a text beside it
  model: string;
  about?: string;
  // The start of the names of the exported files
  name: string;
  own: OwnView[];
  texts: PictureText[];
  exports?: MenuEntry[];
  // What shows in place of the pictures while nothing can be evaluated
  empty: ReactNode;
}

// The model of a fit against the data of one of its observations (see Board). A part of the model,
// i.e. a galaxy or a component of one, can be shown beside it. The bar has the choice of the
// observation and that of the part.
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
  // If the setup changes or has a mistake, the last evaluation stays on the page. An evaluation of
  // another observation or of another run does not.
  const { data: last, error } = useLastAnswer(evaluated);
  const shown = of && last && isSameSubject(last.of, of) ? last : undefined;
  const statistics = of && !error ? statisticsOf(last, of) : null;
  const label = (i: number) =>
    observations[i]?.name ?? statistics?.observations[i]?.label ?? `Observation ${i + 1}`;
  const chi2 = (i: number) => statistics?.observations[i]?.chi2_per_point ?? null;

  // The chosen part, as long as the model has it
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
        // The problems of a new run are among its warnings, so only those of a run are shown here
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

// The statistics of a model. An evaluation with any of its observations has the statistics of all
// of them. Null if the model was not evaluated yet.
function statisticsOf(evaluated: Evaluated | undefined, model: RunModel | SetupModel) {
  const of = evaluated?.of;
  return (of?.kind === 'run' || of?.kind === 'setup') &&
    isSameSubject({ ...of, observation_index: model.observation_index }, model)
    ? evaluated!.statistics
    : null;
}
