// The progress of a run, from the reports that the run writes.
import type { FitProgress, ProgressHistory, ProgressPoint } from '@/shared/api/contract';
import { duration, grouped } from '@/shared/lib/format';

/** Add the report of an event to the reports of a run. The report can already be among them. */
export function grown(history: ProgressHistory, { best, ...point }: FitProgress): ProgressHistory {
  const isKnown = history.points.some(
    ({ stage, nevals, elapsed }) =>
      stage === point.stage && nevals === point.nevals && elapsed === point.elapsed,
  );
  return isKnown ? history : { points: [...history.points, point], best };
}

/**
 * The pace is measured from this number of latest reports, because it can change, e.g. when the
 * machine is busy. The reports must span at least SPAN seconds, because the first reports of a
 * resumed run count work that was done before.
 */
const RECENT = 10;
const SPAN = 1;

/**
 * The time left of the present stage, the fit or the bootstrap, at the pace of the latest reports
 * (s). null if the length of the stage is not known, or if there are not two reports yet.
 */
export function timeLeft(
  points: Pick<ProgressPoint, 'stage' | 'elapsed' | 'done' | 'total'>[],
): number | null {
  const last = points.at(-1);
  if (!last || last.total === null || last.done === null) return null;
  const { stage, done, total } = last;
  const before = points
    .filter((point) => point.stage === stage && point.done !== null && point.done < done)
    .slice(-RECENT)[0];
  if (!before || last.elapsed - before.elapsed < SPAN) return null;
  return ((total - done) * (last.elapsed - before.elapsed)) / (done - before.done!);
}

/** How far the fit or the bootstrap was when the run was stopped, if the length is known. */
export function stoppedText(
  points: Pick<ProgressPoint, 'stage' | 'done' | 'total' | 'unit'>[],
): string {
  const last = points.findLast(({ done, total }) => done !== null && total !== null);
  const at = last ? ` after ${grouped(last.done!)} of ${grouped(last.total!)} ${last.unit}` : '';
  return points.at(-1)?.stage === 'bootstrap'
    ? `Its bootstrap was stopped${at}: its errors are those of the fit without it.`
    : `It was stopped${at}: these are its best values until then.`;
}

/**
 * What a run is doing and how far it is, in a few words: the stage, the number of evaluated models,
 * the elapsed time, and the time left if the length is known.
 */
export function progressText(
  points: ProgressPoint[],
): { doing: string; models: string; left: string | null } | null {
  const last = points.at(-1);
  if (!last) return null;
  const left = timeLeft(points);
  const far =
    last.total !== null && last.done !== null
      ? `, ${grouped(last.done)} of ${grouped(last.total)} ${last.unit}`
      : '';
  return {
    doing: `${DOING[last.stage] ?? last.stage}${far}`,
    models: `${grouped(last.nevals)} evaluations, ${duration(last.elapsed)}`,
    left: left === null ? null : `about ${duration(left)} left`,
  };
}

const DOING: Partial<Record<string, string>> = {
  fit: 'fitting',
  uncertainty: 'the errors',
  bootstrap: 'the bootstrap',
};

/** The name of the quantity that the fit minimises, from the reports. */
export function meritOf(points: ProgressPoint[]): string {
  return points.at(-1)?.merit === 'chi2' ? 'χ²' : 'cost';
}
