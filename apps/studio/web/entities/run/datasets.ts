// The datasets that runs fitted, by their names.
import type { AnyRun } from '@/shared/api/contract';

/**
 * Those of a run, each with the index of its observation (one in place, in its setup, by the
 * name of that; none of a run that has not ended).
 */
export function datasetsOf(run: AnyRun): { observationIndex: number; name: string }[] {
  return ('datasets' in run ? run.datasets : []).map(
    ({ observation_index: observationIndex, name }) => ({
      observationIndex,
      name: name ?? `the data of ${run.setup}`,
    }),
  );
}

/** That which a run fitted alone (null: a joint fit of several). */
export function onlyDataset(run: AnyRun): string | null {
  const datasets = datasetsOf(run);
  return datasets.length === 1 ? datasets[0].name : null;
}

/** Those of several runs, once each. */
export const datasetNames = (runs: AnyRun[]): string[] => [
  ...new Set(runs.flatMap((run) => datasetsOf(run).map(({ name }) => name))),
];
