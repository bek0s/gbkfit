// What a change in a project makes old of what was read of it, whoever made
// it: the index of the project is read again, and what it says that changed
// is asked for again. With the keys of the cache that this is about.
import type { QueryClient, QueryFunctionContext } from '@tanstack/react-query';
import { renewEvaluations, renewViewsOfData } from '@/entities/evaluation/queries';
import { call } from '@/shared/api/client';
import type {
  Piece,
  Project,
  ProjectChanged,
  ProjectSummary,
  RenamedPiece,
} from '@/shared/api/contract';
import { isOfDraft, type DraftPath } from '@/shared/api/drafts';
import { BLOCK_FOLDERS, hasValues } from './blockKinds';
import { changesOf } from './changes';
import { withProjectMoved } from './memory';
import { changeMemory } from './memoryStore';
import type { PieceFolder } from './projectIndex';

export const projectsKey = ['projects'];
export const projectKey = (project: string) => ['project', project];
export const runsKey = (project: string) => ['runs', project] as const;
export const notesKey = (project: string) => ['notes', project];
export const checksKey = (project: string) => ['checks', project];
// (of files of data, by their paths in the workspace)
export const dataFilesKey = ['data-file'];
export const dataHeadersKey = ['data-header'];
const ofPieces = (project: string) => ['pieces', project];
const ofPiece = (project: string) => ['piece', project];
export const piecesKey = (project: string, folder: PieceFolder) => [...ofPieces(project), folder];
export const pieceKey = (project: string, folder: PieceFolder, name: string | null) => [
  ...ofPiece(project),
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
async function readProject({ client, queryKey, signal }: QueryFunctionContext): Promise<Project> {
  const before = client.getQueryData<Project>(queryKey);
  const project = String(queryKey[1]);
  const now = await call('get', '/projects/{project}', { path: { project }, signal });
  if (before) renew(client, project, before, now);
  return now;
}

function renew(client: QueryClient, project: string, before: Project, now: Project): void {
  const { written, gone } = changesOf(before, now);
  const ask = (queryKey: readonly unknown[]) => void client.invalidateQueries({ queryKey });
  if (before.revision !== now.revision) {
    ask(notesKey(project));
    ask(checksKey(project));
  }
  for (const { folder, name } of written) ask(pieceKey(project, folder, name));
  // (of one gone, what its screen shows stays as long as it does)
  for (const { folder, name } of gone)
    client.removeQueries({ queryKey: pieceKey(project, folder, name), type: 'inactive' });
  const changed = [...written, ...gone];
  for (const { folder, name } of changed)
    if (folder === 'params')
      for (const each of BLOCK_FOLDERS) if (hasValues(each)) ask(pieceKey(project, each, name));
  for (const folder of new Set(changed.map((piece) => piece.folder))) {
    ask(piecesKey(project, folder));
    renewEvaluations(client, project, folder);
    renewDrafts(client, project, folder);
  }
  if (before.data_revision !== now.data_revision) {
    ask(dataFilesKey);
    ask(dataHeadersKey);
    renewViewsOfData(client);
    renewEvaluations(client, project, DATA);
    renewDrafts(client, project, DATA);
  }
  // (the runs of a fit renamed are of its new name)
  if (gone.some(({ folder }) => folder === 'setups')) ask(runsKey(project));
}

// The folder of the files of data, which any draft can name
const DATA = 'data';

// The folders of the pieces that what the server works out of a draft reads (see
// draftQuery), by its path, if it reads any: those that the draft names, itself by
// its name, and the setups for the lines that they declare
const OF_SETUP: PieceFolder[] = [
  'galaxies',
  'lenses',
  'observations',
  'psfs',
  'lsfs',
  'noise',
  'datasets',
  'fitters',
  'params',
];
const OF_OBSERVATION: PieceFolder[] = [
  'observations',
  'psfs',
  'lsfs',
  'noise',
  'datasets',
  'setups',
];
const READ: Partial<Record<DraftPath, PieceFolder[]>> = {
  '/descriptions/setup': OF_SETUP,
  '/renders/setup-curves': OF_SETUP,
  '/descriptions/observation': OF_OBSERVATION,
  '/renders/regions': OF_OBSERVATION,
  '/descriptions/galaxy': ['setups'],
  '/descriptions/galaxy-values': ['setups'],
  '/descriptions/dataset-sampling': ['datasets'],
  '/renders/dataset-thumbnail': ['datasets'],
};

// What the server worked out of the drafts of a project, anew, as a piece or a file of
// data that it reads changed. That on the screen is asked again, the other forgotten,
// so that none shows the old values first
function renewDrafts(
  client: QueryClient,
  project: string,
  folder: PieceFolder | typeof DATA,
): void {
  const isOld = ({ queryKey }: { queryKey: readonly unknown[] }) => {
    if (!isOfDraft(queryKey)) return false;
    const [, path, body] = queryKey;
    if (body?.project !== project) return false;
    return folder === DATA || READ[path]?.includes(folder) === true;
  };
  client.removeQueries({ predicate: isOld, type: 'inactive' });
  void client.invalidateQueries({ predicate: isOld });
}

// After a change in a project: its index is read again (see readProject)
export const projectChanged = (client: QueryClient, project: string): Promise<void> =>
  client.invalidateQueries({ queryKey: projectKey(project) });

// The server says that a project was written in, by whoever: its index is
// read again, if it is known and of another revision; and the projects, if
// they are others. Those that this tab changes are read as that ends.
// Resolves once the index is read.
export async function projectWritten(client: QueryClient, written: ProjectChanged): Promise<void> {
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
}

// A project was renamed, in this tab or another: what was read of it is so by its
// new path too, so that its screen stays, with its edits (see followProjects); only
// its index says paths, and is read again
export function projectRenamed(client: QueryClient, before: string, project: string): void {
  changeMemory((memory) => withProjectMoved(memory, before, project));
  for (const key of [projectKey, notesKey, ofPieces, ofPiece])
    for (const [[kind, , ...block], data] of client.getQueriesData({ queryKey: key(before) }))
      client.setQueryData([kind, project, ...block], data);
  void projectChanged(client, project);
}

// A piece of a project was renamed: what was read of it, and of its values,
// is so by its new name too, until it is read again
function pieceRenamed(client: QueryClient, project: string, piece: RenamedPiece): void {
  const { folder, name, before } = piece;
  for (const each of hasValues(folder) ? [folder, 'params' as const] : [folder]) {
    const read = client.getQueryData<Piece>(pieceKey(project, each, before));
    client.setQueryData<Piece>(
      pieceKey(project, each, name),
      (now) => now ?? (read && { ...read, name }),
    );
  }
}
