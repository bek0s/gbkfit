import { useEffect, useMemo } from 'react';
import { useEvaluation } from '@/entities/evaluation/queries';
import type { SetupParam } from '@/entities/fit/groups';
import { useSetupDescription } from '@/entities/fit/queries';
import { itemsOf } from '@/entities/fit/recipe/items';
import { placesOf } from '@/entities/fit/recipe/places';
import { needsSolve, withSolves } from '@/entities/fit/recipe/solves';
import { useItemOptions } from '@/entities/fit/useItemOptions';
import { useEditedPiece } from '@/features/drafts/useEditedPiece';
import type { SetupModel } from '@/shared/api/contract';
import { hasError, type Problem } from '@/shared/lib/problems';
import { useLast, useLastAnswer } from '@/shared/lib/useLast';
import { useSettled } from '@/shared/ui/hooks/useSettled';
import { observationShown, type FitLook } from './board/look';
import type { DraftShown } from './board/ofDraft';

const NO_PARAMS: SetupParam[] = [];

// A new run of a fit, as its screen edits it. It has the recipe, which is saved as a whole, what
// the library says of the recipe, and the model at the start values.
export function useSetupDraft(
  project: string,
  name: string,
  // `look` says what the user looks at. `isShown` says whether the new run is shown in place of a
  // run. The model is evaluated only if it is.
  { look, isShown }: { look: FitLook; isShown: boolean },
) {
  const draft = useEditedPiece(project, 'setups', name);
  const { options, fill } = draft;
  const settled = useSettled(options, 300);
  const description = useSetupDescription(
    settled ? { project, setup: name, content: settled } : null,
  );
  const parameters = description.data?.parameters;
  const isDescribed =
    description.isSuccess && !description.isPlaceholderData && settled === options;

  // A flux scale without a value is solved from the data. The recipe is changed to say so, and its
  // problems are not shown before that is done.
  const isUnsolved =
    parameters !== undefined &&
    options !== undefined &&
    (isDescribed ? withSolves(options, parameters) !== options : parameters.some(needsSolve));
  const isToSolve = isDescribed && isUnsolved;
  useEffect(() => {
    if (isToSolve) fill((now) => withSolves(now, parameters));
  }, [isToSolve, parameters, fill]);
  const isPending = description.isPending || isUnsolved;
  const problems = useMemo(
    () => (isPending ? [] : (description.data?.problems ?? [])),
    [description.data, isPending],
  );
  // A recipe that the library cannot set up keeps the parameters that it had before
  const params =
    useLast(parameters?.length === 0 && hasError(problems) ? undefined : parameters) ?? NO_PARAMS;

  // A recipe with an error is evaluated too, as the model may not need what is wrong, e.g. a limit
  // for the fitter. If the evaluation fails, the last picture stays.
  const observed = itemsOf(options ?? {}, 'observations');
  const seen = observationShown(look, observed.length);
  const of: SetupModel | null =
    options !== undefined && params.length > 0
      ? {
          kind: 'setup',
          project,
          setup: name,
          content: options,
          observation_index: seen,
          part: null,
        }
      : null;
  const evaluated = useEvaluation(isShown && !isToSolve ? of : null);
  const { data: last, error, isStale } = useLastAnswer(evaluated);

  // The problems of the recipe, and those of the evaluation of the observation that is shown, which
  // are warnings. A fit without galaxies has no parameters. The problem that says so is left out,
  // as it adds nothing.
  const isBare = settled !== undefined && itemsOf(settled, 'galaxies').length === 0;
  const notes = error ? undefined : last?.problems;
  const shownProblems = useMemo<Problem[]>(
    () => [
      ...problems.filter((p) => !(isBare && p.path.length === 1 && p.path[0] === 'params')),
      ...(notes ?? []).map((note) => ({ ...note, path: ['observations', seen] })),
    ],
    [problems, isBare, notes, seen],
  );

  const galaxies = useItemOptions(project, options ?? {}, 'galaxies');
  const observations = useItemOptions(project, options ?? {}, 'observations');
  const shown: Omit<DraftShown, 'texts'> = {
    of,
    evaluated,
    observations: observed.map((item, i) => {
      const type = observations[i]?.type;
      return { name: item.name ?? item.piece, type: typeof type === 'string' ? type : null };
    }),
    // Each galaxy has its name in the fit, as in the recipe of a run
    galaxies: itemsOf(options ?? {}, 'galaxies').map(({ name: own }, i) => ({
      ...galaxies[i],
      ...(own !== null && { name: own }),
    })),
    params,
    name,
    isReading: description.isPending,
  };
  return {
    draft,
    // The recipe that is described. Undefined if it has no galaxies, as there is nothing to say of
    // it.
    settled: isBare ? undefined : settled,
    params,
    // The last description of the library, and why there is none if it failed
    description: description.data,
    failed: description.error?.message ?? null,
    // Whether the description is of the recipe as it is now, and whether its problems are not known
    // yet
    isDescribed: isDescribed && !description.isFetching,
    isPending,
    problems: shownProblems,
    places: useMemo(() => placesOf(settled ?? {}), [settled]),
    // The reduced χ² of the model at the start values, if it is known
    startChi2: of === null || isStale ? null : (last?.statistics?.reduced_chi2 ?? null),
    shown,
  };
}
