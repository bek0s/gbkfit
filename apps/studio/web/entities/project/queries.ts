// Reads and changes of projects. renewal/renew.ts says what is read again after a change.
import {
  queryOptions,
  useMutation,
  useQuery,
  useQueryClient,
  type QueryClient,
} from '@tanstack/react-query';
import { call } from '@/shared/api/client';
import type { PieceFolder, ProjectSummary } from '@/shared/api/contract';
import { referencesTo, type Reference } from './links';
import { inWorkspace } from './paths';
import { indexOf } from './projectIndex';

export const projectsKey = ['projects'] as const;
export const projectKey = (project: string) => ['project', project] as const;
export const notesKey = (project: string) => ['notes', project] as const;

/** Whether a key belongs to the index of a project. */
export const isIndex = (queryKey: readonly unknown[]): queryKey is ReturnType<typeof projectKey> =>
  queryKey[0] === projectKey('')[0];

/**
 * The index of a project. When it changes, the outdated answers about the project are read again.
 */
export const projectQuery = (project: string) =>
  queryOptions({
    queryKey: projectKey(project),
    queryFn: ({ signal }) => call('get', '/projects/{project}', { path: { project }, signal }),
  });

/** Read the index of a project again after a change. */
export const projectChanged = (client: QueryClient, project: string): Promise<void> =>
  client.invalidateQueries({ queryKey: projectKey(project) });

const pathsOf = (projects: ProjectSummary[]) => projects.map(({ path }) => path);

// The paths of the projects of the workspace
export function useProjects() {
  return useQuery({
    queryKey: projectsKey,
    select: pathsOf,
    queryFn: () => call('get', '/projects'),
  });
}

// The index of a project. Nothing is read if the path is null.
export function useProject(path: string | null) {
  return useQuery({ ...projectQuery(path ?? ''), enabled: path !== null, select: indexOf });
}

// The pieces of a project that name a piece; undefined until the index is read
export function useReferences(
  project: string,
  folder: PieceFolder,
  name: string,
): Reference[] | undefined {
  const index = useProject(project).data;
  return index && referencesTo(index.links, { folder, name });
}

// The path of the file of a piece. A piece that the project does not have yet gets a YAML file.
export function usePiecePath(project: string, folder: string, name: string): string {
  const listed = useProject(project).data?.pieceOf(folder, name)?.file;
  return listed ?? inWorkspace(`${folder}/${name}.yaml`, project);
}

// Create a project in a folder of the workspace
export function useCreateProject() {
  const client = useQueryClient();
  return useMutation({
    mutationKey: projectsKey,
    mutationFn: (path: string) => call('post', '/projects', { body: { path } }),
    onSuccess: () => client.invalidateQueries({ queryKey: projectsKey }),
  });
}

// Update a project from an older version of GBKFIT. The server keeps a copy of the old project
// beside it. Afterwards everything is read again.
export function useMigrateProject() {
  const client = useQueryClient();
  return useMutation({
    mutationKey: projectsKey,
    mutationFn: (project: string) => call('post', '/migrations', { body: { project } }),
    onSuccess: () => client.invalidateQueries(),
  });
}

// Delete a project and all its files
export function useDeleteProject() {
  const client = useQueryClient();
  return useMutation({
    mutationKey: projectsKey,
    mutationFn: async (path: string) => {
      await call('delete', '/projects/{project}', { path: { project: path } });
    },
    onSuccess: () => client.invalidateQueries({ queryKey: projectsKey }),
  });
}

// The notes of a project. The text is empty if it has none.
export function useNotes(project: string) {
  return useQuery({
    queryKey: notesKey(project),
    queryFn: () => call('get', '/notes/{project}', { path: { project } }),
  });
}

// Save the notes of a project. `basedOn` is the revision that the user has edited, or ANY to
// replace whatever is there. The call resolves to the saved notes.
export function useWriteNotes(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ text, basedOn }: { text: string; basedOn: string }) =>
      call('put', '/notes/{project}', { path: { project }, body: { text }, basedOn }),
    onSuccess: (notes) => {
      client.setQueryData(notesKey(project), notes);
      return projectChanged(client, project);
    },
  });
}
