// The log of a run, which is read in pieces as it grows.
import type { Log, LogLine } from '@/shared/api/contract';

/** Append the next piece of a log. Its first line can continue the last message. */
export function joined(before: Log, next: Log): Log {
  const last = before.lines.at(-1);
  const [first, ...rest] = next.lines;
  if (last === undefined || first === undefined || first.time !== null)
    return { lines: [...before.lines, ...next.lines], end: next.end };
  const message = `${last.message}\n${first.message}`;
  return { lines: [...before.lines.slice(0, -1), { ...last, message }, ...rest], end: next.end };
}

/** The time of a line, in full and without the day. Both are empty if the line has no time. */
export function timesOf({ time }: LogLine): { full: string; hour: string } {
  return { full: time ?? '', hour: time?.split(' ')[1] ?? '' };
}
