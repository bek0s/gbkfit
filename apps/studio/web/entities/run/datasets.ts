// The names of the datasets that a run has fitted.
import type { AnyRun } from '@/shared/api/contract';

/**
 * The datasets of a run, each with the index of its observation. A dataset without a name of its
 * own, because its options are in the setup, is named after the setup. A run that has not ended has
 * none.
 */
export function datasetsOf(run: AnyRun): { observationIndex: number; name: string }[] {
  return ('datasets' in run ? run.datasets : []).map(
    ({ observation_index: observationIndex, name }) => ({
      observationIndex,
      name: name ?? `the data of ${run.setup}`,
    }),
  );
}

/** The dataset of a run; null if the run has fitted several. */
export function onlyDataset(run: AnyRun): string | null {
  const datasets = datasetsOf(run);
  return datasets.length === 1 ? datasets[0].name : null;
}

/** The datasets of several runs, each once. */
export const datasetNames = (runs: AnyRun[]): string[] => [
  ...new Set(runs.flatMap((run) => datasetsOf(run).map(({ name }) => name))),
];
