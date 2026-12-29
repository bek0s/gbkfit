import type { Options } from '@/entities/library/schema';
import type { Place } from '@/shared/lib/problems';
import { datasetOf } from './datasets';
import { IN_PLACE, itemLabel, itemsOf, type Section } from './items';

const KINDS: [Section, string][] = [
  ['galaxies', 'galaxy'],
  ['lenses', 'lens'],
  ['observations', 'observation'],
];

// What the items of a fit and its datasets are called, by their paths
export function placesOf(setup: Options): Place[] {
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
