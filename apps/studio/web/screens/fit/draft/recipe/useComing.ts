import { withMissingResidual } from '@/entities/fit/recipe/likelihood';
import type { Options } from '@/entities/library/schema';
import { useDescribeObservation } from '@/shared/api/queries';
import { useRecipe } from './context';

// Edits the recipe as an observation, by name or by its options in the fit, or its
// first dataset comes into it. If the model of it can have values missing where the
// data have some, as the library says, the fit starts with what they count as.
export function useComing() {
  const { project, edit } = useRecipe();
  const describe = useDescribeObservation(project);
  return async (observation: string | Options, change: (setup: Options) => Options) => {
    // The problems of one that cannot be read are at its row
    const canMiss = await describe.mutateAsync(observation).then(
      (described) => described.missing_values === true,
      () => false,
    );
    edit((setup) => (canMiss ? withMissingResidual(change(setup)) : change(setup)));
  };
}
