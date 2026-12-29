// The data of a fit: at the position of each observation a dataset of the project by
// name, one in place, or null. Without the section, no observation has data.
import type { Options } from '@/entities/library/schema';
import { itemsOf } from './items';
import { ofEach, withPositions } from './positions';

// The section is a list, or one item
function datasetsOf(setup: Options): unknown[] {
  const value = setup.datasets;
  return Array.isArray(value) ? value : value === undefined ? [] : [value];
}

// The data that the observation at an index is paired with, null for none
export function datasetOf(setup: Options, index: number): unknown {
  return datasetsOf(setup)[index] ?? null;
}

// The setup with the data of its observations changed, given those of each
export function withDatasets(setup: Options, change: (datasets: unknown[]) => unknown[]): Options {
  const count = itemsOf(setup, 'observations').length;
  return withPositions(setup, 'datasets', change(ofEach(datasetsOf(setup), count)));
}

// The setup with the observation at an index paired with a dataset of the project by
// name, or with none
export function withDataset(setup: Options, index: number, dataset: string | null): Options {
  return withDatasets(setup, (datasets) => datasets.with(index, dataset));
}

// The setup with the data of two observations swapped, as where a dataset is moved to
// another observation, which gives its own in return
export function withDatasetsSwapped(setup: Options, first: number, second: number): Options {
  return withDatasets(setup, (datasets) =>
    datasets.with(first, datasets[second]).with(second, datasets[first]),
  );
}
