// Updates the cache when an event of the server reports a change. The server also reports the
// changes that this tab has made itself.
import type { Query, QueryClient } from '@tanstack/react-query';
import { evaluatedBy } from '@/entities/evaluation/queries';
import { projectKey, isIndex, projectChanged, projectsKey } from '@/entities/project/queries';
import {
  isComparedWith,
  runChanged,
  runDeleted,
  runProgressed,
  runsQuery,
} from '@/entities/run/queries';
import { isGoing } from '@/entities/run/states';
import type { Project, ProjectChanged, ProjectSummary, ServerEvent } from '@/shared/api/contract';
import { pieceRenamed, projectRenamed, screenRenamed } from './renames';

type Change = Extract<ServerEvent, { type: 'run' | 'run-deleted' | 'progress' | 'project' }>;

export function renewBy(client: QueryClient, event: Change): void {
  switch (event.type) {
    case 'run':
      runChanged(client, event.run);
      // A run that was resumed can have a new best fit
      if (!isGoing(event.run))
        void client.invalidateQueries({ predicate: isMadeOfRun(event.run.id) });
      break;
    case 'run-deleted':
      runDeleted(client, event);
      client.removeQueries({ predicate: isMadeOfRun(event.run_id) });
      break;
    case 'progress':
      runProgressed(client, event);
      break;
    case 'project':
      void projectWritten(client, event);
  }
}

/**
 * Called when the stream of events is connected. Changes from the time without a connection are not
 * known, so the answers are read again. When the page has just started, most answers are new. Then
 * only the projects, their indexes, their runs and failed answers are read again.
 */
export function renewAll(client: QueryClient, isStart: boolean): void {
  const tellsOfOthers = ({ queryKey, state }: Query) =>
    state.status === 'error' ||
    isIndex(queryKey) ||
    [projectsKey, runsQuery('').queryKey].some(([kind]) => kind === queryKey[0]);
  void client.invalidateQueries(isStart ? { predicate: tellsOfOthers } : {});
}

const isMadeOfRun =
  (runId: string) =>
  ({ queryKey }: Pick<Query, 'queryKey'>) => {
    const model = evaluatedBy(queryKey);
    return (model?.kind === 'run' && model.run_id === runId) || isComparedWith(queryKey, runId);
  };

/**
 * Called when a project was written by anyone. If the page knows the project with another revision,
 * its index is read again. If the project is new or gone, the list of projects is read again,
 * unless a change of this tab is still running, because the list is read when that change ends.
 */
async function projectWritten(client: QueryClient, written: ProjectChanged): Promise<void> {
  const { project, revision, moved_from: before, renamed } = written;
  if (before !== null) projectRenamed(client, before, project);
  if (renamed !== null) pieceRenamed(client, project, renamed);
  const projects = client.getQueryData<ProjectSummary[]>(projectsKey);
  const isListed = projects?.some(({ path }) => path === project) ?? false;
  if (isListed !== (revision !== null) && client.isMutating({ mutationKey: projectsKey }) === 0)
    void client.invalidateQueries({ queryKey: projectsKey });
  const known = client.getQueryData<Project>(projectKey(project));
  if (known && revision !== null && known.revision !== revision)
    await projectChanged(client, project);
  if (renamed !== null) screenRenamed(client, project, renamed);
}
