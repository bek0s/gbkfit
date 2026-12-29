// How far a fit is, as it runs, from its reports (see the library's
// FitProgress)
import type { FitReport } from '../../api/queries';
import { grouped } from '../../components/format';

// The reports that the pace of a fit is taken from: the latest ones, as
// it can change (e.g. on a machine that does something else too), and the
// least time they span (seconds): the first ones of a fit resumed are of
// what it had done
const RECENT = 10;
const SPAN = 1;

type Progress = Pick<FitReport, 'stage' | 'elapsed' | 'done' | 'total'>;

// The time left of what a fit is doing (its fit, or its bootstrap), at
// the pace of its latest reports (seconds); null of a length not known, or
// until two reports tell the pace
export function timeLeft(reports: Progress[]): number | null {
  const last = reports.at(-1);
  if (!last || last.total === null || last.done === null) return null;
  const { stage, done, total } = last;
  const before = reports
    .filter((r) => r.stage === stage && r.done !== null && r.done < done)
    .slice(-RECENT)[0];
  if (!before || last.elapsed - before.elapsed < SPAN) return null;
  return ((total - done) * (last.elapsed - before.elapsed)) / (done - before.done!);
}

// Where a fit was stopped, by its reports: how far its fit or its
// bootstrap was, of a known length
export function stoppedText(
  reports: Pick<FitReport, 'stage' | 'done' | 'total' | 'unit'>[],
): string {
  const last = reports.findLast((report) => report.done !== null && report.total !== null);
  const at = last ? ` after ${grouped(last.done!)} of ${grouped(last.total!)} ${last.unit}` : '';
  return reports.at(-1)?.stage === 'bootstrap'
    ? `Its bootstrap was stopped${at}: its errors are those of the fit without it.`
    : `It was stopped${at}: these are its best values until then.`;
}
