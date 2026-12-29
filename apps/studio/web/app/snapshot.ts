// What the worker of the events of the server (see stream.worker.ts) tells
// the tabs of Studio; and all that the events change, as they tell it: the
// snapshot that every connection begins with, and what each changes in it.
import type { ServerEvent, Snapshot } from '@/shared/api/contract';

// How the connection is: connected; disconnected, if the server cannot be
// reached; or refused, if it does not take the token (it started again,
// with another)
export type Connection = 'connected' | 'disconnected' | 'refused';

export type StreamMessage = { connection: Connection } | { event: ServerEvent };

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
    case 'preferences':
      return { ...now, preferences: event.preferences };
    default:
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
