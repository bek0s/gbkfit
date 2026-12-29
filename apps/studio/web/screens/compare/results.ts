// The results that a comparison shows, and what is known of each: its
// result as its run keeps it, its best fit, and that evaluated against a
// dataset that it fitted.
import { useRunDetails } from '@/entities/run/queries';
import type { AnyRun, FitResult, RunDetail } from '@/shared/api/contract';
import { useSetupsObserved } from '@/shared/api/queries';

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
  observed: ReturnType<typeof useSetupsObserved>[number];
}

// What is known of results, each evaluated against a dataset, if it fitted
// it (of the others, against the first of their own, if asked for)
export function useKnown(results: CompareResult[], dataset: string, withOthers: boolean): Known[] {
  const details = useRunDetails(results.map((result) => result.run));
  const observed = useSetupsObserved(
    results.map((result, i) => {
      const observation = observationOf(result, dataset);
      return {
        path: result.run.run,
        setup:
          details[i].data?.best_fit_recipe && (observation !== undefined || withOthers)
            ? null
            : undefined,
        observation: observation ?? result.datasets[0]?.observation ?? 0,
      };
    }),
  );
  return results.map((result, i) => ({
    result,
    detail: details[i].data,
    isRead: !details[i].isLoading,
    fit: details[i].data?.result ?? null,
    observed: observed[i],
  }));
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
export function chi2On({ result, fit, observed }: Known, dataset: string): number | null {
  if (aloneOn(result) === dataset) return fit?.statistics.reduced_chi2 ?? null;
  return (
    observed.data?.merits?.observations[observationOf(result, dataset) ?? -1]?.reduced_chi2 ?? null
  );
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
