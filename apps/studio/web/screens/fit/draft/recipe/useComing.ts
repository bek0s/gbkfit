import { useQueryClient } from '@tanstack/react-query';
import { withMissingResidual } from '@/entities/fit/recipe/likelihood';
import { observationDescriptionQuery } from '@/entities/observation/queries';
import type { Options } from '@/shared/lib/options';
import { useRecipe } from './context';

// Edits the recipe when an observation, or the first dataset, is added to it. The observation is
// given by its name or by its options in the fit.
//
// The library says whether the model of an observation can lack values where the data have some. If
// it can, the recipe also says what such values count as.
export function useComing() {
  const { project, edit } = useRecipe();
  const client = useQueryClient();
  return async (observation: string | Options, change: (setup: Options) => Options) => {
    // If the observation cannot be read, its row shows the problem
    const canMiss = await client
      .fetchQuery(observationDescriptionQuery({ project, content: observation }))
      .then(
        (described) => described.can_miss_values === true,
        () => false,
      );
    edit((setup) => (canMiss ? withMissingResidual(change(setup)) : change(setup)));
  };
}
