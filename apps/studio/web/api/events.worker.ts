// The connection of a browser to the events of the server (its route
// /events), which all its tabs of Studio share: a browser keeps six
// connections to a server at most, and with one for each tab a seventh
// would never load. The name of the worker is the address of the events,
// with their token. It posts to each tab EventMessages.
const EVENTS = ['job', 'run', 'progress', 'render', 'preferences'] as const;

// What a tab hears: that the events are connected or not, or one of them,
// with its data
export type EventMessage = { type: 'connected' | 'disconnected' } | { type: (typeof EVENTS)[number]; data: string };

// (how long to wait before another try, if the browser gave up, in ms)
const RETRY = 3000;

const worker = self as unknown as { name: string; onconnect: (event: MessageEvent) => void };
const tabs: MessagePort[] = [];
let connected = false;

function tell(message: EventMessage): void {
  for (const tab of tabs) tab.postMessage(message);
}

function connect(): void {
  const source = new EventSource(worker.name);
  source.onopen = () => {
    connected = true;
    tell({ type: 'connected' });
  };
  source.onerror = () => {
    connected = false;
    tell({ type: 'disconnected' });
    if (source.readyState === EventSource.CLOSED) setTimeout(connect, RETRY);
  };
  for (const type of EVENTS) source.addEventListener(type, (event) => tell({ type, data: event.data }));
}

worker.onconnect = (event) => {
  const tab = event.ports[0];
  tabs.push(tab);
  if (connected) tab.postMessage({ type: 'connected' } satisfies EventMessage);
};
connect();
