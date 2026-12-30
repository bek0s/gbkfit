// What the events of the server that tell of a change do to what was read. One that this tab
// made, whose answer it has, is told of too.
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
      // One that went on has another best fit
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
 * The events are heard from now on. What changed while they were not is asked for again: as the
 * page starts, only what tells of the other changes (the projects, their indexes and their
 * runs), and what could not be read, as the rest was read a moment ago.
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
 * A project was written in, by whoever: its index is read again, if it is known and of another
 * revision; and the projects, if they are others. Those that this tab changes are read as that
 * ends.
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
