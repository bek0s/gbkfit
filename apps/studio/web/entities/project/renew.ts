// What a change in a project makes old of what was read of it, whoever made
// it: the index of the project is read again, and what it says that changed
// is asked for again. With the keys of the cache that this is about.
import type { QueryClient, QueryFunctionContext } from '@tanstack/react-query';
import { call } from '@/shared/api/client';
import type { Project } from '@/shared/api/contract';
import { keys } from '@/shared/api/queries';
import { BLOCK_FOLDERS, hasValues } from './blockKinds';
import { changesOf } from './changes';
import type { PieceFolder } from './projectIndex';

export const projectsKey = ['projects'];
const projectKey = (project: string) => ['project', project];
export const runsKey = (project: string) => ['runs', project] as const;
export const notesKey = (project: string) => ['notes', project];
export const piecesKey = (project: string, folder: PieceFolder) => ['pieces', project, folder];
export const pieceKey = (project: string, folder: PieceFolder, name: string | null) => [
  'piece',
  project,
  folder,
  name,
];

// The index of a project
export const projectQuery = (project: string) => ({
  queryKey: projectKey(project),
  queryFn: readProject,
});

// Read the index of a project, and with it what it says that changed since
// it was last read
async function readProject({ client, queryKey }: QueryFunctionContext): Promise<Project> {
  const before = client.getQueryData<Project>(queryKey);
  const project = String(queryKey[1]);
  const now = await call('get', '/projects/{project}', { path: { project } });
  if (before) renew(client, project, before, now);
  return now;
}

function renew(client: QueryClient, project: string, before: Project, now: Project): void {
  const { written, gone } = changesOf(before, now);
  const ask = (queryKey: readonly unknown[]) => void client.invalidateQueries({ queryKey });
  if (before.revision !== now.revision) ask(notesKey(project));
  for (const { folder, name } of written) ask(pieceKey(project, folder, name));
  // (of one gone, what its screen shows stays as long as it does)
  for (const { folder, name } of gone)
    client.removeQueries({ queryKey: pieceKey(project, folder, name), type: 'inactive' });
  const changed = [...written, ...gone];
  for (const { folder, name } of changed)
    if (folder === 'params')
      for (const each of BLOCK_FOLDERS) if (hasValues(each)) ask(pieceKey(project, each, name));
  for (const folder of new Set(changed.map((piece) => piece.folder)))
    ask(piecesKey(project, folder));
  if (changed.some(({ folder }) => folder !== 'setups' && folder !== 'comparisons'))
    renewSetups(client);
  // (the runs of a fit renamed are of its new name)
  if (gone.some(({ folder }) => folder === 'setups')) ask(runsKey(project));
}

// The setups described and evaluated anew, as a piece that they may name
// changed: their keys have their options alone, not those of their pieces.
// Those on the screen are asked again, the others forgotten, so that none
// shows the old values first
function renewSetups(client: QueryClient): void {
  for (const view of ['setup', 'setup-observed', 'setup-curves']) {
    const queryKey = keys.view(view);
    client.removeQueries({ queryKey, type: 'inactive' });
    void client.invalidateQueries({ queryKey });
  }
}

// After a change in a project: its index is read again (see readProject)
export const projectChanged = (client: QueryClient, project: string): Promise<void> =>
  client.invalidateQueries({ queryKey: projectKey(project) });
