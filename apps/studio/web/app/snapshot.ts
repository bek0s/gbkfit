// The messages between the tabs of the Studio and the worker of the events of the server (see
// stream.worker.ts), and the snapshot that the events describe. Every connection starts with a
// snapshot, and each event changes it.
import { isGoing, withProgress } from '@/entities/run/states';
import type { AnyRun, Run, ServerEvent, Snapshot } from '@/shared/api/contract';

// The state of the connection. It is 'disconnected' if the server cannot be reached. It is
// 'refused' if the server does not take the token, as it started again with another one.
export type Connection = 'connected' | 'disconnected' | 'refused';

export type StreamMessage = { connection: Connection } | { event: ServerEvent };

/** What a tab tells the worker: that it goes, or that it is back, if the browser returns to it */
export type TabMessage = 'gone' | 'back';

/** The snapshot after an event. Null if there is no snapshot yet. */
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
    // These events change nothing in the snapshot
    case 'project':
      return now;
  }
}

// The list with one item as it is now. The item keeps its place, or goes to the end if it is new.
// It is taken out if `isKept` is false.
function withOne<T extends { id: string }>(all: T[], one: T, isKept: boolean): T[] {
  if (!isKept) return all.filter(({ id }) => id !== one.id);
  return all.some(({ id }) => id === one.id)
    ? all.map((other) => (other.id === one.id ? one : other))
    : [...all, one];
}

// How many runs that ended are kept and listed. A new snapshot has as many.
export const ENDED = 8;

// The runs with one run as it is now. The run keeps its place. It goes to the end if it is new, if
// it started again, or if it ended. If more than ENDED runs have ended, the oldest goes. A run that
// cannot be read is taken out.
function withRun(runs: Run[], run: AnyRun): Run[] {
  if (run.state === 'unreadable') return runs.filter((one) => one.id !== run.id);
  const before = runs.find((one) => one.id === run.id);
  // A run that ended long ago and whose files changed is not added
  if (before === undefined && !isGoing(run)) return runs;
  if (before !== undefined && isGoing(before) === isGoing(run))
    return runs.map((one) => (one === before ? run : one));
  const all = [...runs.filter((one) => one !== before), run];
  const gone = all.filter((one) => !isGoing(one)).slice(0, -ENDED);
  return all.filter((one) => !gone.includes(one));
}
