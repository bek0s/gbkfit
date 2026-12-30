// The data of a fit. The section has an item for each observation, in the same order: the name of a
// dataset, the options of a dataset, or null. Without the section no observation has data.
import type { Options } from '@/shared/lib/options';
import { itemsOf } from './items';
import { ofEach, withPositions } from './positions';

// The section can be a single item in place of a list
function datasetsOf(setup: Options): unknown[] {
  const value = setup.datasets;
  return Array.isArray(value) ? value : value === undefined ? [] : [value];
}

// The data of the observation at an index; null if it has none
export function datasetOf(setup: Options, index: number): unknown {
  return datasetsOf(setup)[index] ?? null;
}

// The index of the first observation without data; null if all have data
export function freeObservation(setup: Options): number | null {
  const free = itemsOf(setup, 'observations').findIndex((_, i) => datasetOf(setup, i) === null);
  return free < 0 ? null : free;
}

// The setup with changed data. `change` gets the data of each observation.
export function withDatasets(setup: Options, change: (datasets: unknown[]) => unknown[]): Options {
  const count = itemsOf(setup, 'observations').length;
  return withPositions(setup, 'datasets', change(ofEach(datasetsOf(setup), count)));
}

// The setup with a dataset of the project for the observation at an index, or without data for it
export function withDataset(setup: Options, index: number, dataset: string | null): Options {
  return withDatasets(setup, (datasets) => datasets.with(index, dataset));
}

// The setup with a dataset for its first observation without data. If all have data, the setup does
// not change.
export function withDatasetAdded(setup: Options, dataset: string): Options {
  const free = freeObservation(setup);
  return free === null ? setup : withDataset(setup, free, dataset);
}

// The setup with the data of two observations swapped, e.g. after the user has moved a dataset to
// another observation
export function withDatasetsSwapped(setup: Options, first: number, second: number): Options {
  return withDatasets(setup, (datasets) =>
    datasets.with(first, datasets[second]).with(second, datasets[first]),
  );
}
