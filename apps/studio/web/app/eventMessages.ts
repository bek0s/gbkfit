// What the worker of the events (see events.worker.ts) tells the tabs of
// Studio: how its connection to the server is, or an event of the server,
// with its data.

export const EVENTS = ['job', 'run', 'progress', 'render', 'preferences'] as const;

// How the connection is: connected; disconnected, if the server cannot be
// reached; or refused, if it does not take the token (it started again,
// with another)
export type Connection = 'connected' | 'disconnected' | 'refused';

export type EventMessage = { type: Connection } | { type: (typeof EVENTS)[number]; data: string };
