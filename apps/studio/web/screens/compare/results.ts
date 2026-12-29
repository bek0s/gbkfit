// The results that a comparison shows, and what is known of each: its
// result as its run keeps it, its best fit, and that evaluated against a
// dataset that it fitted.
import { useQueries, type UseQueryResult } from '@tanstack/react-query';
import { evaluationQuery, type Evaluated } from '@/entities/evaluation/queries';
import { useRunDetails } from '@/entities/run/queries';
import type { AnyRun, FitResult, RunDetail } from '@/shared/api/contract';

export interface CompareResult {
  // The run, its title, that short (beside the others) and its name in
  // files, its colour (of CSS), the datasets that it fitted, each at its
  // observation, and whether it is left out of the pictures and the curves
  run: AnyRun;
  title: string;
  short: string;
  name: string;
  colour: string;
  datasets: { observation: number; name: string }[];
  isHidden: boolean;
}

export interface Known {
  result: CompareResult;
  // undefined: not read yet, or it cannot be
  detail: RunDetail | undefined;
  isRead: boolean;
  // (null: none, or not read yet)
  fit: FitResult | null;
  // Its evaluation at its best fit, through its observation of the dataset asked for
  evaluation: UseQueryResult<Evaluated>;
}

// What is known of results, each evaluated against a dataset, if it fitted
// it (of the others, against the first of their own, if asked for)
export function useKnown(results: CompareResult[], dataset: string, withOthers: boolean): Known[] {
  const details = useRunDetails(results.map((result) => result.run));
  const evaluations = useQueries({
    queries: keyed(
      results.map((result, i) => {
        const own = observationOf(result, dataset);
        const observation = own ?? result.datasets[0]?.observation ?? 0;
        const hasBestFit = Boolean(details[i].data?.best_fit_recipe);
        return {
          ...evaluationQuery({ kind: 'run', run: result.run.run, observation, part: null }),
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

// Queries side by side: each that is not asked has a key of its own, by which there is
// nothing, not what was known when it was
function keyed<Q extends { queryKey: readonly unknown[]; enabled?: boolean }>(queries: Q[]): Q[] {
  return queries.map((query, i) =>
    query.enabled === false ? { ...query, queryKey: ['none', i] } : query,
  );
}

// The observation of a dataset by a result (undefined: it did not fit it)
export function observationOf(result: CompareResult, dataset: string): number | undefined {
  return result.datasets.find(({ name }) => name === dataset)?.observation;
}

// The type of the observation of a dataset by any of the results (null: not
// known yet)
export function typeOfDataset(known: Known[], dataset: string): string | null {
  return known.reduce<string | null>(
    (type, { result, detail }) =>
      type ?? detail?.observations[observationOf(result, dataset) ?? -1]?.type ?? null,
    null,
  );
}

// The χ² reduced of a result on a dataset that it fitted (null: not known):
// of one that it fitted alone, that of the fit, which counts its free values
// (those of a fit of several are of no one dataset)
export function chi2On({ result, fit, evaluation }: Known, dataset: string): number | null {
  if (aloneOn(result) === dataset) return fit?.statistics.reduced_chi2 ?? null;
  const { observations = [] } = evaluation.data?.statistics ?? {};
  return observations[observationOf(result, dataset) ?? -1]?.chi2_per_point ?? null;
}

// The dataset that a result fitted alone (null: it fitted several)
export function aloneOn(result: CompareResult): string | null {
  return result.datasets.length === 1 ? result.datasets[0].name : null;
}

// The best of the results that fitted a dataset alone: that of the least
// BIC (null: not two of them have one)
export function bestOn(known: Known[], dataset: string | null): Known | null {
  const comparable = known.filter(
    (k) => dataset !== null && aloneOn(k.result) === dataset && bicOf(k) !== null,
  );
  return comparable.length < 2
    ? null
    : comparable.reduce((best, k) => (bicOf(k)! < bicOf(best)! ? k : best));
}

export function bicOf(known: Known): number | null {
  return known.fit?.statistics.bic ?? null;
}
