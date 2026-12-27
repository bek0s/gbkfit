// How long a fit takes, in words: before it runs, from the time of a
// model, which the server measures, and the models that its fitter
// evaluates (see the server's /setups/cost); and as it runs, from its
// reports (see the library's FitProgress).
import type { FitReport, useSetupCost } from '../../api/queries';
import { duration, grouped, significant } from '../../components/format';

export type FitCost = NonNullable<ReturnType<typeof useSetupCost>['data']>;

// The reports that the pace of a fit is taken from: the latest ones, as
// it can change (e.g. on a machine that does something else too), and the
// least time they span (seconds): the first ones of a fit resumed are of
// what it had done
const RECENT = 10;
const SPAN = 1;

// A time that can be short (e.g. '80 ms', '1.2 s', '14 min 06 s')
export function shortTime(seconds: number): string {
  if (seconds < 1) return `${significant(1000 * seconds, 2)} ms`;
  return seconds < 10 ? `${significant(seconds, 2)} s` : duration(seconds);
}

// What a fit of a cost takes on a number of workers: the time of a model,
// and of all of its models, if they are known, else of a step of it
export function costText({ seconds, models, unit, parts, refits }: FitCost, workers: number): string {
  const on = workers > 1 ? ` on ${workers} workers` : '';
  const all = models === null ? null : models * (parts ?? 1);
  const time = all === null ? '' : `, ${parts === null ? `a ${unit}` : 'the fit'} (${grouped(all)} models) about ${shortTime((all * seconds) / workers)}${on}`;
  return `A model takes about ${shortTime(seconds)}${time}${refits === null ? '' : `; then ${grouped(refits)} refits`}.`;
}

type Progress = Pick<FitReport, 'stage' | 'elapsed' | 'done' | 'total'>;

// The time left of what a fit is doing (its fit, or its bootstrap), at
// the pace of its latest reports (seconds); null of a length not known, or
// until two reports tell the pace
export function timeLeft(reports: Progress[]): number | null {
  const last = reports.at(-1);
  if (!last || last.total === null || last.done === null) return null;
  const { stage, done, total } = last;
  const before = reports.filter((r) => r.stage === stage && r.done !== null && r.done < done).slice(-RECENT)[0];
  if (!before || last.elapsed - before.elapsed < SPAN) return null;
  return ((total - done) * (last.elapsed - before.elapsed)) / (done - before.done!);
}

// Where a fit was stopped, by its reports: how far its fit or its
// bootstrap was, of a known length
export function stoppedText(reports: Pick<FitReport, 'stage' | 'done' | 'total' | 'unit'>[]): string {
  const last = reports.findLast((report) => report.done !== null && report.total !== null);
  const at = last ? ` after ${grouped(last.done!)} of ${grouped(last.total!)} ${last.unit}` : '';
  return reports.at(-1)?.stage === 'bootstrap' ? `Its bootstrap was stopped${at}: its errors are those of the fit without it.` : `It was stopped${at}: these are its best values until then.`;
}
