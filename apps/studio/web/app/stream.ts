// The events of the server as they come (see stream.worker.ts). What an event brings is put where
// the screens read it (see api/streamed.ts), and what it makes out of date is read again.
import { useQueryClient, type QueryClient } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { renewAll, renewBy } from '@/entities/renewal/events';
import type { ServerEvent, Snapshot } from '@/shared/api/contract';
import { loadPreferences, preferencesChanged } from '@/shared/api/preferences';
import { eventsUrl, preparationsQuery, recentRunsQuery, rendersQuery } from '@/shared/api/streamed';
import { after, type Connection, type StreamMessage, type TabMessage } from './snapshot';

/** Follows the events and returns the state of the connection. Null if it is not known yet. */
export function useStream(): Connection | null {
  const client = useQueryClient();
  const [connection, setConnection] = useState<Connection | null>(null);
  useEffect(() => {
    let snapshot: Snapshot | null = null;
    const worker = new SharedWorker(new URL('./stream.worker.ts', import.meta.url), {
      type: 'module',
      name: eventsUrl(),
    });
    worker.port.onmessage = ({ data }: MessageEvent<StreamMessage>) => {
      if ('connection' in data) setConnection(data.connection);
      else snapshot = hear(client, data.event, snapshot);
    };
    const tell = (message: TabMessage) => worker.port.postMessage(message);
    const leave = () => tell('gone');
    const comeBack = ({ persisted }: PageTransitionEvent) => persisted && tell('back');
    window.addEventListener('pagehide', leave);
    window.addEventListener('pageshow', comeBack);
    return () => {
      window.removeEventListener('pagehide', leave);
      window.removeEventListener('pageshow', comeBack);
      leave();
      worker.port.close();
    };
  }, [client]);
  return connection;
}

/** Takes in an event and returns the snapshot after it. Null if there is none yet. */
function hear(client: QueryClient, event: ServerEvent, before: Snapshot | null): Snapshot | null {
  const now = after(before, event);
  client.setQueryData(rendersQuery.queryKey, now?.renders);
  client.setQueryData(preparationsQuery.queryKey, now?.preparations);
  client.setQueryData(recentRunsQuery.queryKey, now?.runs);
  switch (event.type) {
    case 'snapshot':
      // If the server started again, it can be another version, so the page is loaded again
      if (before !== null && before.server.instance !== event.server.instance)
        window.location.reload();
      renewAll(client, before === null);
      if (event.preferences === null) void loadPreferences();
      else preferencesChanged(event.preferences);
      break;
    case 'run':
    case 'run-deleted':
    case 'progress':
    case 'project':
      renewBy(client, event);
      break;
    case 'preferences':
      preferencesChanged(event.preferences);
  }
  return now;
}
