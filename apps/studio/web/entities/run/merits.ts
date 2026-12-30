// Which results can be compared by their merits, which of them is the best, and the lowest merits
// of the runs of a fit.
import type { AnyRun } from '@/shared/api/contract';
import { hasConverged, hasResult, type FittedRun } from './states';

/**
 * Whether two runs have fitted the same data with the same likelihoods and the same number of
 * points. Only then can their χ² and BIC be compared.
 */
function areComparable(a: FittedRun, b: FittedRun): boolean {
  return (
    a === b ||
    (a.data_revision !== null &&
      a.data_revision === b.data_revision &&
      a.statistics.npoints === b.statistics.npoints)
  );
}

export interface Ranked {
  run: FittedRun;
  bic: number;
}

/**
 * The runs that have a BIC, the lowest BIC first. The list is empty if they cannot all be compared.
 */
export function rankedByBic(runs: AnyRun[]): Ranked[] {
  const ranked = runs
    .filter(hasResult)
    .flatMap((run) => (run.statistics.bic === null ? [] : [{ run, bic: run.statistics.bic }]));
  return ranked.every(({ run }) => areComparable(run, ranked[0].run))
    ? ranked.sort((a, b) => a.bic - b.bic)
    : [];
}

/**
 * The difference between the BIC of a run and the lowest BIC of the runs that can be compared with
 * it; null if the run has no BIC or there is no other run.
 */
export function bicBehind(run: AnyRun, runs: AnyRun[]): number | null {
  if (!hasResult(run) || run.statistics.bic === null) return null;
  const ranked = rankedByBic(runs.filter((one) => hasResult(one) && areComparable(one, run)));
  return ranked.length < 2 ? null : run.statistics.bic - ranked[0].bic;
}

export type Merit = 'reduced_chi2' | 'bic';

interface Lowest {
  run: FittedRun;
  value: number;
}

export interface Merits {
  /** The latest run with a result; null if no run has one. */
  last: FittedRun | null;
  /**
   * The runs that can be compared with the last one. If some of them have converged, only those.
   */
  compared: FittedRun[];
  /** The lowest merits of the compared runs. */
  lowest: Record<Merit, Lowest | null>;
}

/** The merits of the runs of a fit. The runs are given in order, the oldest first. */
export function meritsOf(runs: AnyRun[]): Merits {
  const fitted = runs.filter(hasResult);
  const last = fitted.at(-1) ?? null;
  const alike = fitted.filter((run) => last !== null && areComparable(run, last));
  const converged = alike.filter(hasConverged);
  const compared = converged.length > 0 ? converged : alike;
  return {
    last,
    compared,
    lowest: { reduced_chi2: lowestOf(compared, 'reduced_chi2'), bic: lowestOf(compared, 'bic') },
  };
}

function lowestOf(runs: FittedRun[], merit: Merit): Lowest | null {
  return runs.reduce<Lowest | null>((least, run) => {
    const value = run.statistics[merit];
    return value === null || (least !== null && value >= least.value) ? least : { run, value };
  }, null);
}
