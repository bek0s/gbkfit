// The events of the server (see events.worker.ts): what changed, so that
// the page asks again, the reports of the progress of fits, and the
// preferences of the user, as they changed (see api/preferences.ts).
// Returns how the connection to them is (null: not known yet).
import { useQueryClient, type QueryClient } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import type { Connection, EventMessage } from './events.worker';
import type { components } from './schema';
import { loadPreferences, preferencesChanged } from './preferences';
import { servesAnother } from './workspace';
import { tokenUrl } from './client';
import { keys } from './queries';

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
        // (a job changes state; a run appears in its project, and among
        // the runs of its fits, which comparisons offer)
        case 'job':
        case 'run':
          if (message.type === 'job') refreshResumed(client, JSON.parse(message.data) as components['schemas']['JobInfo']);
          void client.invalidateQueries({ queryKey: keys.jobs });
          void client.invalidateQueries({ queryKey: ['project'] });
          void client.invalidateQueries({ queryKey: ['run'] });
          void client.invalidateQueries({ queryKey: ['fitted'] });
          break;
        // (a report of the progress of a fit, kept by its job)
        case 'progress': {
          const { job, report } = JSON.parse(message.data) as { job: string; report: unknown };
          client.setQueryData(keys.progress(job), report);
          break;
        }
        // (a render that runs long starts, reaches a stage, or ends)
        case 'render':
          void client.invalidateQueries({ queryKey: keys.renders });
          break;
        case 'preferences':
          preferencesChanged((JSON.parse(message.data) as { values: Record<string, unknown> }).values);
      }
    };
    const worker = new SharedWorker(new URL('./events.worker.ts', import.meta.url), { type: 'module', name: tokenUrl('/api/v1/events') });
    worker.port.onmessage = (event: MessageEvent<EventMessage>) => heard(event.data);
    return () => worker.port.close();
  }, [client]);
  return connection;
}

// Ask again for the files of a run resumed, and for what is made of them,
// as its job ends: it wrote them again, and each is read once
function refreshResumed(client: QueryClient, job: components['schemas']['JobInfo']): void {
  const { run } = job;
  if (job.task !== 'resume' || job.ended === null || run === null) return;
  const ofRun = (part: unknown) => typeof part === 'string' && (part === run || part.startsWith(`${run}/`));
  void client.invalidateQueries({ predicate: ({ queryKey }) => queryKey.some(ofRun) });
}
