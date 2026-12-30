// The results of a comparison and what is known of each: the result that its run keeps, its best
// fit, and the evaluation of its best fit against a dataset that it fitted
import { useQueries, type UseQueryResult } from '@tanstack/react-query';
import { onlyDataset } from '@/entities/run/datasets';
import { evaluationQuery, type Evaluated } from '@/entities/evaluation/queries';
import { useRunDetails } from '@/entities/run/queries';
import type { AnyRun, FitResult, RunDetail } from '@/shared/api/contract';

export interface CompareResult {
  // A result of a comparison. `short` is its title in short, as it stands beside others, and `name`
  // its name in files. `colour` is a colour of CSS. `datasets` are those that the run fitted, each
  // with the index of its observation. A hidden result is left out of the pictures and the curves.
  run: AnyRun;
  title: string;
  short: string;
  name: string;
  colour: string;
  datasets: { observationIndex: number; name: string }[];
  isHidden: boolean;
}

export interface Known {
  result: CompareResult;
  // Undefined while it is read, or if it cannot be read
  detail: RunDetail | undefined;
  isRead: boolean;
  // Null if there is none, or while it is read
  fit: FitResult | null;
  // The evaluation of the best fit with the observation of the chosen dataset
  evaluation: UseQueryResult<Evaluated>;
}

// What is known of the results, each evaluated against `dataset`. A result that did not fit that
// dataset is evaluated against the first of its own, if `withOthers` is set.
export function useKnown(results: CompareResult[], dataset: string, withOthers: boolean): Known[] {
  const details = useRunDetails(results.map((result) => result.run));
  const evaluations = useQueries({
    queries: keyed(
      results.map((result, i) => {
        const own = observationOf(result, dataset);
        const observationIndex = own ?? result.datasets[0]?.observationIndex ?? 0;
        const hasBestFit = Boolean(details[i].data?.best_fit_recipe);
        return {
          ...evaluationQuery({
            kind: 'run',
            run_id: result.run.id,
            observation_index: observationIndex,
            part: null,
          }),
          enabled: hasBestFit && (own !== undefined || withOthers),
        };
      }),
    ),
  });
  return results.map((result, i) => ({
    result,
    detail: details[i].data,
    isRead: !details[i].isLoading,
    fit: details[i].data?.result ?? null,
    evaluation: evaluations[i],
  }));
}

// Gives each query that is not enabled a key of its own. There is nothing under such a key. Under
// its real key, the query would give the answer that it had when it was enabled.
function keyed<Q extends { queryKey: readonly unknown[]; enabled?: boolean }>(queries: Q[]): Q[] {
  return queries.map((query, i) =>
    query.enabled === false ? { ...query, queryKey: ['none', i] } : query,
  );
}

// The index of the observation of a dataset in a result. Undefined if the result did not fit the
// dataset.
export function observationOf(result: CompareResult, dataset: string): number | undefined {
  return result.datasets.find(({ name }) => name === dataset)?.observationIndex;
}

// The type of the observation of a dataset, from any of the results. Null if it is not known yet.
export function typeOfDataset(known: Known[], dataset: string): string | null {
  return known.reduce<string | null>(
    (type, { result, detail }) =>
      type ?? detail?.observations[observationOf(result, dataset) ?? -1]?.type ?? null,
    null,
  );
}

// The reduced χ² of a result on a dataset that it fitted. Null if it is not known. If the result
// fitted only this dataset, it is that of the fit, which takes the number of free values into
// account. In a joint fit, the free values belong to no single dataset, so it is the χ² per point.
export function chi2On({ result, fit, evaluation }: Known, dataset: string): number | null {
  if (onlyDataset(result.run) === dataset) return fit?.statistics.reduced_chi2 ?? null;
  const { observations = [] } = evaluation.data?.statistics ?? {};
  return observations[observationOf(result, dataset) ?? -1]?.chi2_per_point ?? null;
}
