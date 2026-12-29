// How far a run is, by the reports that it writes as it goes.
import type { FitProgress, ProgressHistory, ProgressPoint } from '@/shared/api/contract';
import { duration, grouped } from '@/shared/lib/format';

/** The reports of a run with one that an event told, which can be among them. */
export function grown(history: ProgressHistory, { best, ...point }: FitProgress): ProgressHistory {
  const isKnown = history.points.some(
    ({ stage, nevals, elapsed }) =>
      stage === point.stage && nevals === point.nevals && elapsed === point.elapsed,
  );
  return isKnown ? history : { points: [...history.points, point], best };
}

/**
 * How many of the latest reports the pace of a run is taken from, as it can
 * change (e.g. on a machine that does something else too), and the least time
 * that they span (s): the first ones of a run that goes on are of what it had
 * done.
 */
const RECENT = 10;
const SPAN = 1;

/**
 * The time left of what a run is doing (its fit, or its bootstrap), at the pace
 * of its latest reports (s); null of a length not known, or until two reports
 * tell the pace.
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

/** Where a run was stopped: how far its fit or its bootstrap was, of a known length. */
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
 * What a run is doing, and how far it is, in a few words each: its stage, the
 * models evaluated and the time so far, and the time left, of a length known.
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

/** What a run makes as small as it can, as its reports call it. */
export function meritOf(points: ProgressPoint[]): string {
  return points.at(-1)?.merit === 'chi2' ? 'χ²' : 'cost';
}
