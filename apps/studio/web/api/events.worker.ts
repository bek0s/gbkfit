// The connection of a browser to the events of the server (its route
// /events), which all its tabs of Studio share: a browser keeps six
// connections to a server at most, and with one for each tab a seventh
// would never load. The name of the worker is the address of the events,
// with their token. It posts to each tab EventMessages.
const EVENTS = ['job', 'run', 'progress', 'render', 'preferences'] as const;

// How the connection is: connected; disconnected, if the server cannot be
// reached; or refused, if it does not take the token (it started again,
// with another)
export type Connection = 'connected' | 'disconnected' | 'refused';

// What a tab hears: how the connection is, or an event, with its data
export type EventMessage = { type: Connection } | { type: (typeof EVENTS)[number]; data: string };

// (how long to wait before another try, if the browser gave up, in ms)
const RETRY = 3000;

const worker = self as unknown as { name: string; onconnect: (event: MessageEvent) => void };
const tabs: MessagePort[] = [];
// (null: not known yet)
let connection: Connection | null = null;

function tell(message: EventMessage): void {
  for (const tab of tabs) tab.postMessage(message);
}

function become(now: Connection): void {
  connection = now;
  tell({ type: now });
}

function connect(): void {
  const source = new EventSource(worker.name);
  source.onopen = () => become('connected');
  source.onerror = async () => {
    const closed = source.readyState === EventSource.CLOSED;
    if (connection !== 'refused') become('disconnected');
    if (!closed) return;
    become((await isRefused()) ? 'refused' : 'disconnected');
    setTimeout(connect, RETRY);
  };
  for (const type of EVENTS) source.addEventListener(type, (event) => tell({ type, data: event.data }));
}

// Whether the server answers, but not to the token (an EventSource does
// not say why it failed)
async function isRefused(): Promise<boolean> {
  try {
    const { status } = await fetch(worker.name, { signal: AbortSignal.timeout(RETRY) });
    return status === 401;
  } catch {
    return false;
  }
}

worker.onconnect = (event) => {
  const tab = event.ports[0];
  tabs.push(tab);
  if (connection !== null) tab.postMessage({ type: connection } satisfies EventMessage);
};
connect();
