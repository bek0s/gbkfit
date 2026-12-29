// The lowest merits of the runs of a fit.
import { comparedRuns } from '@/entities/fit/shownRuns';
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
  // Of the runs compared with it: those that fit the same data the same way, and of
  // them those that converged, if any did
  lowest: Record<Merit, Lowest | null>;
}

export function meritsOf(runs: AnyRun[]): Merits {
  const fitted = runs.filter(hasResult);
  const last = fitted.at(-1) ?? null;
  const compared = comparedRuns(
    fitted
      .filter((run) => run === last || isAlike(run, last))
      .map((run) => ({ run, converged: hasConverged(run) })),
  ).map(({ run }) => run);
  return {
    last,
    lowest: { reduced_chi2: lowestOf(compared, 'reduced_chi2'), bic: lowestOf(compared, 'bic') },
  };
}

// Whether two runs fitted the same data the same way, over as many of their values, so
// that their merits can be compared
function isAlike(run: FittedRun, other: FittedRun | null): boolean {
  return (
    other !== null &&
    run.data_revision !== null &&
    run.data_revision === other.data_revision &&
    run.statistics.npoints === other.statistics.npoints
  );
}

function lowestOf(runs: FittedRun[], merit: Merit): Lowest | null {
  return runs.reduce<Lowest | null>((least, run) => {
    const value = run.statistics[merit];
    return value === null || (least !== null && value >= least.value) ? least : { run, value };
  }, null);
}
