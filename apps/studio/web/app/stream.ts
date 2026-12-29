// The events of the server (see stream.worker.ts), as they come: what they
// tell is put where the screens read it (see api/streamed.ts), and what
// they make old is asked for again.
import { useQueryClient, type Query, type QueryClient } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { isBlockFolder } from '@/entities/project/blockKinds';
import { blockMoved } from '@/entities/project/place';
import { projectKey, projectsKey, projectWritten, runsKey } from '@/entities/project/renew';
import { fitMoved, runChanged, runDeleted, runProgressed } from '@/entities/run/queries';
import { tokenUrl } from '@/shared/api/client';
import type { RenamedPiece, ServerEvent, Snapshot } from '@/shared/api/contract';
import { loadPreferences, preferencesChanged } from '@/shared/api/preferences';
import { preparationsQuery, recentRunsQuery, rendersQuery } from '@/shared/api/streamed';
import { after, type Connection, type StreamMessage, type TabMessage } from './snapshot';

/** Follow the events; returns how the connection is (null: not known yet). */
export function useStream(): Connection | null {
  const client = useQueryClient();
  const [connection, setConnection] = useState<Connection | null>(null);
  useEffect(() => {
    let snapshot: Snapshot | null = null;
    const worker = new SharedWorker(new URL('./stream.worker.ts', import.meta.url), {
      type: 'module',
      name: tokenUrl('/events'),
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

/** Take an event in; returns the snapshot (null: none yet) after it. */
function hear(client: QueryClient, event: ServerEvent, before: Snapshot | null): Snapshot | null {
  const now = after(before, event);
  client.setQueryData(rendersQuery.queryKey, now?.renders);
  client.setQueryData(preparationsQuery.queryKey, now?.preparations);
  client.setQueryData(recentRunsQuery.queryKey, now?.runs);
  switch (event.type) {
    case 'snapshot':
      // (a server started anew: what the page shows, and the page itself,
      // can be of another)
      if (before !== null && before.server.instance !== event.server.instance)
        window.location.reload();
      // (what changed while not connected; as the page starts, only what all else follows:
      // the rest was asked for a moment ago)
      void client.invalidateQueries(before === null ? { predicate: isFollowed } : {});
      if (event.preferences === null) void loadPreferences();
      else preferencesChanged(event.preferences);
      break;
    case 'run':
      runChanged(client, event.run);
      break;
    case 'run-deleted':
      runDeleted(client, event);
      break;
    case 'progress':
      runProgressed(client, event);
      break;
    case 'project':
      void projectWritten(client, event).then(
        () => event.renamed && pieceRenamed(client, event.project, event.renamed),
      );
      break;
    case 'preferences':
      preferencesChanged(event.preferences);
  }
  return now;
}

// Whether a query is one of those that the others are renewed by: the projects, the index of
// each (see readProject) and its runs; or could not be read
const isFollowed = ({ queryKey, state }: Query) =>
  state.status === 'error' || FOLLOWED.includes(String(queryKey[0]));
const FOLLOWED = [projectsKey, projectKey(''), runsKey('')].map(([kind]) => kind);

/** A block was renamed, in this tab or another: its screen stays, with its edits. */
function pieceRenamed(client: QueryClient, project: string, piece: RenamedPiece): void {
  const { folder, name, before } = piece;
  if (folder === 'setups') fitMoved(client, project, before, name);
  if (isBlockFolder(folder)) blockMoved(project, { folder, name: before }, name);
}
