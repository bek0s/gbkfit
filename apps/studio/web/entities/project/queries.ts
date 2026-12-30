// What the page reads of projects and changes of them (see also
// renewal/renew.ts: what a change makes old).
import {
  queryOptions,
  useMutation,
  useQuery,
  useQueryClient,
  type QueryClient,
} from '@tanstack/react-query';
import { call } from '@/shared/api/client';
import type { ProjectSummary } from '@/shared/api/contract';
import { referencesTo, type Reference } from './links';
import { inWorkspace } from './paths';
import { indexOf, type PieceFolder } from './projectIndex';

export const projectsKey = ['projects'] as const;
export const projectKey = (project: string) => ['project', project] as const;
export const notesKey = (project: string) => ['notes', project] as const;

/** Whether a key is that of the index of a project. */
export const isIndex = (queryKey: readonly unknown[]): queryKey is ReturnType<typeof projectKey> =>
  queryKey[0] === projectKey('')[0];

/** The index of a project, which tells what changed in it: the rest is renewed by it. */
export const projectQuery = (project: string) =>
  queryOptions({
    queryKey: projectKey(project),
    queryFn: ({ signal }) => call('get', '/projects/{project}', { path: { project }, signal }),
  });

/** After a change in a project: its index is read again. */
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

// The index of a project (none: of no path)
export function useProject(path: string | null) {
  return useQuery({ ...projectQuery(path ?? ''), enabled: path !== null, select: indexOf });
}

// The blocks of a project that name one of its blocks (undefined: not known
// yet)
export function useReferences(
  project: string,
  folder: PieceFolder,
  name: string,
): Reference[] | undefined {
  const index = useProject(project).data;
  return index && referencesTo(index.links, { folder, name });
}

// The file of a block of a project by its folder and name: the one the
// project lists (YAML or JSON), or the YAML file of a new one
export function useBlockPath(project: string, folder: string, name: string): string {
  const listed = useProject(project).data?.pieceOf(folder, name)?.file;
  return listed ?? inWorkspace(`${folder}/${name}.yaml`, project);
}

// Make a project in a folder of the workspace
export function useCreateProject() {
  const client = useQueryClient();
  return useMutation({
    mutationKey: projectsKey,
    mutationFn: (path: string) => call('post', '/projects', { body: { path } }),
    onSuccess: () => client.invalidateQueries({ queryKey: projectsKey }),
  });
}

// Update a project made with an older GBKFIT, beside a copy of it as it
// was; all that was read is read again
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

// The notes of a project ('' if it has none)
export function useNotes(project: string) {
  return useQuery({
    queryKey: notesKey(project),
    queryFn: () => call('get', '/notes/{project}', { path: { project } }),
  });
}

// Write the notes of a project: the change of those of a revision, or of
// whatever they are now (ANY); resolves to them as written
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
