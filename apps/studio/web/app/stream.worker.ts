// The connection of a browser to the events of the server (its route
// /events), which all its tabs of Studio share: a browser keeps six
// connections to a server at most, and with one for each tab a seventh
// would never load. The name of the worker is the address of the events,
// with their token. A tab that joins hears first how the connection is, and
// all that the events told so far.
import type { ServerEvent, Snapshot } from '@/shared/api/contract';
import { after, type Connection, type StreamMessage, type TabMessage } from './snapshot';

declare const self: SharedWorkerGlobalScope;

// (how long to wait before another try, if the browser gave up, in ms)
const RETRY = 3000;

const tabs = new Set<MessagePort>();
// (null: not known yet)
let connection: Connection | null = null;
let snapshot: Snapshot | null = null;

function tell(message: StreamMessage): void {
  for (const tab of tabs) tab.postMessage(message);
}

function become(now: Connection): void {
  connection = now;
  tell({ connection });
}

function connect(): void {
  const source = new EventSource(self.name);
  source.onopen = () => become('connected');
  source.onmessage = ({ data }: MessageEvent<string>) => {
    const event = JSON.parse(data) as ServerEvent;
    snapshot = after(snapshot, event);
    tell({ event });
  };
  source.onerror = async () => {
    const closed = source.readyState === EventSource.CLOSED;
    if (connection !== 'refused') become('disconnected');
    if (!closed) return;
    become((await isRefused()) ? 'refused' : 'disconnected');
    setTimeout(connect, RETRY);
  };
}

// Whether the server answers, but not to the token (an EventSource does
// not say why it failed)
async function isRefused(): Promise<boolean> {
  try {
    const { status } = await fetch(self.name, { signal: AbortSignal.timeout(RETRY) });
    return status === 401;
  } catch {
    return false;
  }
}

function join(tab: MessagePort): void {
  tabs.add(tab);
  if (connection !== null) tab.postMessage({ connection } satisfies StreamMessage);
  if (snapshot !== null) tab.postMessage({ event: snapshot } satisfies StreamMessage);
}

self.onconnect = ({ ports: [tab] }) => {
  tab.onmessage = ({ data }: MessageEvent<TabMessage>) => {
    if (data === 'gone') tabs.delete(tab);
    else join(tab);
  };
  join(tab);
};
connect();
