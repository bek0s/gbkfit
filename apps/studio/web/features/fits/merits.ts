// The lowest merits of the runs of a fit.
import { comparedRuns } from '@/entities/fit/shownRuns';
import { areComparable } from '@/entities/run/merits';
import { hasConverged, hasResult, type FittedRun } from '@/entities/run/states';
import type { AnyRun } from '@/shared/api/contract';

export type Merit = 'reduced_chi2' | 'bic';

interface Lowest {
  run: FittedRun;
  value: number;
}

export interface Merits {
  // The latest run with a result; null: none has one
  last: FittedRun | null;
  // Of the runs that can be compared with it, and of them those that converged, if any did
  lowest: Record<Merit, Lowest | null>;
}

export function meritsOf(runs: AnyRun[]): Merits {
  const fitted = runs.filter(hasResult);
  const last = fitted.at(-1) ?? null;
  const compared = comparedRuns(
    fitted
      .filter((run) => last !== null && areComparable(run, last))
      .map((run) => ({ run, converged: hasConverged(run) })),
  ).map(({ run }) => run);
  return {
    last,
    lowest: { reduced_chi2: lowestOf(compared, 'reduced_chi2'), bic: lowestOf(compared, 'bic') },
  };
}

function lowestOf(runs: FittedRun[], merit: Merit): Lowest | null {
  return runs.reduce<Lowest | null>((least, run) => {
    const value = run.statistics[merit];
    return value === null || (least !== null && value >= least.value) ? least : { run, value };
  }, null);
}
