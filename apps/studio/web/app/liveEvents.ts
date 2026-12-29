// The events of the server (see events.worker.ts): what changed, so that
// the page asks again, the reports of the progress of fits, and the
// preferences of the user, as they changed (see api/preferences.ts).
// Returns how the connection to them is (null: not known yet).
import { hashKey, useQueryClient, type QueryClient, type QueryKey } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { tokenUrl } from '@/shared/api/client';
import type { Preferences } from '@/shared/api/contract';
import { loadPreferences, preferencesChanged } from '@/shared/api/preferences';
import { keys, type RunningRun } from '@/shared/api/queries';
import { servesAnother } from '@/shared/api/workspace';
import type { Connection, EventMessage } from './eventMessages';

export function useServerEvents(): Connection | null {
  const client = useQueryClient();
  const [connection, setConnection] = useState<Connection | null>(null);
  useEffect(() => {
    const heard = (message: EventMessage) => {
      switch (message.type) {
        case 'connected':
          setConnection('connected');
          // (what the page shows is not of the folder served now)
          void servesAnother().then((another) => another && window.location.reload());
          // (what changed while not connected)
          void client.invalidateQueries();
          void loadPreferences();
          break;
        case 'disconnected':
        case 'refused':
          setConnection(message.type);
          break;
        // (a job changes state, or a run does; it appears in its project,
        // and among the runs of its fits, which comparisons offer)
        case 'job':
        case 'run':
          if (message.type === 'run')
            refreshEnded(
              client,
              JSON.parse(message.data) as { run: string; status: string | null },
            );
          for (const queryKey of [keys.jobs, keys.running, ['project'], ['run'], ['fitted']])
            void askAgain(client, queryKey);
          break;
        // (a report of the progress of a fit, kept by its run)
        case 'progress': {
          const { run, report } = JSON.parse(message.data) as Pick<RunningRun, 'run' | 'report'>;
          client.setQueryData<RunningRun[]>(keys.running, (runs) =>
            runs?.map((one) => (one.run === run ? { ...one, report } : one)),
          );
          break;
        }
        // (a render that runs long starts, reaches a stage, or ends)
        case 'render':
          void askAgain(client, keys.renders);
          break;
        case 'preferences':
          preferencesChanged(
            (JSON.parse(message.data) as { preferences: Preferences }).preferences,
          );
      }
    };
    const worker = new SharedWorker(new URL('./events.worker.ts', import.meta.url), {
      type: 'module',
      name: tokenUrl('/events'),
    });
    worker.port.onmessage = (event: MessageEvent<EventMessage>) => heard(event.data);
    return () => worker.port.close();
  }, [client]);
  return connection;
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
