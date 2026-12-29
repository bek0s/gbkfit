// The events of the server (see stream.worker.ts), as they come: what they
// tell is put where the screens read it (see api/streamed.ts), and what
// they make old is asked for again.
import { hashKey, useQueryClient, type QueryClient, type QueryKey } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { tokenUrl } from '@/shared/api/client';
import type { ServerEvent, Snapshot } from '@/shared/api/contract';
import { loadPreferences, preferencesChanged } from '@/shared/api/preferences';
import { keys, type RunningRun } from '@/shared/api/queries';
import { preparationsQuery, rendersQuery } from '@/shared/api/streamed';
import { after, type Connection, type StreamMessage } from './snapshot';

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
    return () => worker.port.close();
  }, [client]);
  return connection;
}

/** Take an event in; returns the snapshot (null: none yet) after it. */
function hear(client: QueryClient, event: ServerEvent, before: Snapshot | null): Snapshot | null {
  const now = after(before, event);
  client.setQueryData(rendersQuery.queryKey, now?.renders);
  client.setQueryData(preparationsQuery.queryKey, now?.preparations);
  switch (event.type) {
    case 'snapshot':
      // (a server started anew: what the page shows, and the page itself,
      // can be of another)
      if (before !== null && before.server.instance !== event.server.instance)
        window.location.reload();
      // (what changed while not connected)
      void client.invalidateQueries();
      if (event.preferences === null) void loadPreferences();
      else preferencesChanged(event.preferences);
      break;
    // (a job changes state, or a run does; it appears in its project, and
    // among the runs of its fits, which comparisons offer)
    case 'job':
    case 'run-status':
      if (event.type === 'run-status') refreshEnded(client, event);
      for (const queryKey of [keys.jobs, keys.running, ['project'], ['run'], ['fitted']])
        void askAgain(client, queryKey);
      break;
    // (a report of the progress of a fit, kept by its run)
    case 'report':
      client.setQueryData<RunningRun[]>(keys.running, (runs) =>
        runs?.map((one) =>
          one.run === event.run
            ? { ...one, report: event.report as unknown as RunningRun['report'] }
            : one,
        ),
      );
      break;
    case 'preferences':
      preferencesChanged(event.preferences);
  }
  return now;
}

// What is asked again, by its key, and whether it changed meanwhile
const asked = new Map<string, boolean>();

// Ask again for what changed; if it is being asked, once more after its
// answer: events can come faster than answers (e.g. of several short fits),
// and one that threw away the answer awaited would leave the page as it was
async function askAgain(client: QueryClient, queryKey: QueryKey): Promise<void> {
  const key = hashKey(queryKey);
  if (asked.has(key)) {
    asked.set(key, true);
    return;
  }
  do {
    asked.set(key, false);
    await client.invalidateQueries({ queryKey });
  } while (asked.get(key));
  asked.delete(key);
}

// Ask again for the files of a run that ended, and for what is made of
// them: one that was resumed wrote them again, and each is read once
function refreshEnded(
  client: QueryClient,
  { run, status }: { run: string; status: string | null },
): void {
  if (status === 'running') return;
  const ofRun = (part: unknown) =>
    typeof part === 'string' && (part === run || part.startsWith(`${run}/`));
  void client.invalidateQueries({ predicate: ({ queryKey }) => queryKey.some(ofRun) });
}
