// Which results of runs can be compared by their merits, which is the best of them, and the
// lowest merits of the runs of a fit.
import type { AnyRun } from '@/shared/api/contract';
import { hasConverged, hasResult, type FittedRun } from './states';

/**
 * Whether two runs fitted the same data the same way, over as many of their values: then
 * their χ² and their BICs can be compared.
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

/** The runs that have a BIC, that of the least first; none if they cannot all be compared. */
export function rankedByBic(runs: AnyRun[]): Ranked[] {
  const ranked = runs
    .filter(hasResult)
    .flatMap((run) => (run.statistics.bic === null ? [] : [{ run, bic: run.statistics.bic }]));
  return ranked.every(({ run }) => areComparable(run, ranked[0].run))
    ? ranked.sort((a, b) => a.bic - b.bic)
    : [];
}

/**
 * How far the BIC of a run is behind the best of the runs that can be compared with it
 * (null: it has none, or there is no other).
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
  /** The latest run with a result (null: none has one). */
  last: FittedRun | null;
  /** The runs that can be compared with it, and of them those that converged, if any did. */
  compared: FittedRun[];
  /** Of these. */
  lowest: Record<Merit, Lowest | null>;
}

/** The merits of the runs of a fit, the oldest first. */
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
