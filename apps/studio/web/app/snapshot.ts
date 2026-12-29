// What the worker of the events of the server (see stream.worker.ts) tells
// the tabs of Studio; and all that the events change, as they tell it: the
// snapshot that every connection begins with, and what each changes in it.
import { isGoing, withProgress } from '@/entities/run/states';
import type { AnyRun, Run, ServerEvent, Snapshot } from '@/shared/api/contract';

// How the connection is: connected; disconnected, if the server cannot be
// reached; or refused, if it does not take the token (it started again,
// with another)
export type Connection = 'connected' | 'disconnected' | 'refused';

export type StreamMessage = { connection: Connection } | { event: ServerEvent };

/** What a tab tells the worker: that it goes, or is back (as the browser goes back to it). */
export type TabMessage = 'gone' | 'back';

/** A snapshot (null: none yet) after an event. */
export function after(now: Snapshot | null, event: ServerEvent): Snapshot | null {
  if (event.type === 'snapshot') return event;
  if (now === null) return null;
  switch (event.type) {
    case 'render':
      return {
        ...now,
        renders: withOne(now.renders, event.render, event.render.state === 'running'),
      };
    case 'preparation':
      return { ...now, preparations: withOne(now.preparations, event.preparation, true) };
    case 'run':
      return { ...now, runs: withRun(now.runs, event.run) };
    case 'run-deleted':
      return { ...now, runs: now.runs.filter(({ id }) => id !== event.run_id) };
    case 'progress':
      return { ...now, runs: withProgress(now.runs, event) };
    case 'preferences':
      return { ...now, preferences: event.preferences };
    // (nothing of the snapshot)
    case 'project':
      return now;
  }
}

// Those with one of them as it is now: in its place, at the end if it is
// new, or no longer there
function withOne<T extends { id: string }>(all: T[], one: T, isKept: boolean): T[] {
  if (!isKept) return all.filter(({ id }) => id !== one.id);
  return all.some(({ id }) => id === one.id)
    ? all.map((other) => (other.id === one.id ? one : other))
    : [...all, one];
}

// How many of what ended is kept and listed, as many as in a new snapshot
export const ENDED = 8;

// The runs with one of them as it is now: in its place, or at the end if it
// is new, began again, or ended, of which the oldest then goes; and without
// one that cannot be read
function withRun(runs: Run[], run: AnyRun): Run[] {
  if (run.state === 'unreadable') return runs.filter((one) => one.id !== run.id);
  const before = runs.find((one) => one.id === run.id);
  // (one of long ago, whose files changed)
  if (before === undefined && !isGoing(run)) return runs;
  if (before !== undefined && isGoing(before) === isGoing(run))
    return runs.map((one) => (one === before ? run : one));
  const all = [...runs.filter((one) => one !== before), run];
  const gone = all.filter((one) => !isGoing(one)).slice(0, -ENDED);
  return all.filter((one) => !gone.includes(one));
}
