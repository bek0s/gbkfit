import type { Options } from '@/shared/lib/options';
import type { ProblemPlace } from '@/shared/lib/problems';
import { datasetOf } from './datasets';
import { IN_PLACE, itemLabel, itemsOf, type RecipeSection } from './items';

const KINDS: [RecipeSection, string][] = [
  ['galaxies', 'galaxy'],
  ['lenses', 'lens'],
  ['observations', 'observation'],
];

// The labels of the items of a fit and of their datasets, by their paths
export function placesOf(setup: Options): ProblemPlace[] {
  const items = KINDS.flatMap(([section, kind]) =>
    itemsOf(setup, section).map((item, i) => ({
      path: [section, i],
      label: `The ${kind} ${itemLabel(item)}`,
    })),
  );
  const datasets = itemsOf(setup, 'observations').flatMap((_, i) => {
    const dataset = datasetOf(setup, i);
    if (dataset === null) return [];
    const name = typeof dataset === 'string' ? dataset : IN_PLACE;
    return [{ path: ['datasets', i], label: `The dataset ${name}` }];
  });
  return [...items, ...datasets];
}
