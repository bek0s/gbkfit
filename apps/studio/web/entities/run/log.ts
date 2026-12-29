// The log of a run, read as it grows.
import type { Log, LogLine } from '@/shared/api/contract';

/** A log, and what was read after it: whose first line can go on with its last message. */
export function joined(before: Log, next: Log): Log {
  const last = before.lines.at(-1);
  const [first, ...rest] = next.lines;
  if (last === undefined || first === undefined || first.time !== null)
    return { lines: [...before.lines, ...next.lines], end: next.end };
  const message = `${last.message}\n${first.message}`;
  return { lines: [...before.lines.slice(0, -1), { ...last, message }, ...rest], end: next.end };
}

/** When a line was written, in full and by the hour ('' of one that does not say). */
export function timesOf({ time }: LogLine): { full: string; hour: string } {
  const [day, hour] = (time ?? '').split('T');
  return hour === undefined ? { full: '', hour: '' } : { full: `${day} ${hour}`, hour };
}
