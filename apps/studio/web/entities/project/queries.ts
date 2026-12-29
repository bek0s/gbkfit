// What the page reads of projects and changes of them, with their keys in its
// cache.
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { ApiError, call } from '@/shared/api/client';
import type { ProjectName } from '@/shared/api/contract';
import { keys, readText } from '@/shared/api/queries';
import { indexOf, type ProjectIndex } from './projectIndex';

const pathsOf = (projects: ProjectName[]) => projects.map(({ path }) => path);

// The paths of the projects of the workspace
export function useProjects() {
  return useQuery({
    queryKey: keys.projects,
    select: pathsOf,
    queryFn: () => call('get', '/projects'),
  });
}

// The index of a project (none: of no path)
export function useProject(path: string | null) {
  return useQuery({ ...projectQuery(path), select: indexOf });
}

// The query of a project, as the server says it (none: of no path)
export function projectQuery(path: string | null) {
  return {
    queryKey: keys.project(path ?? ''),
    enabled: path !== null,
    queryFn: () => call('get', '/projects/{project}', { path: { project: path ?? '' } }),
  };
}

// The file of a block of a project by its folder and name: the one the
// project lists (YAML or JSON), or the YAML file of a new one (as
// joinPath, which this module cannot import: it imports this module)
export function blockPath(
  project: string,
  info: ProjectIndex | undefined,
  folder: string,
  name: string,
): string {
  const file = `${folder}/${name}.yaml`;
  return info?.pieceOf(folder, name)?.file ?? (project === '.' ? file : `${project}/${file}`);
}

// The file of a block of a project (see blockPath), as the project is read
export function useBlockPath(project: string, folder: string, name: string): string {
  return blockPath(project, useProject(project).data, folder, name);
}

// Make a project in a folder of the workspace
export function useCreateProject() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (path: string) => call('post', '/projects', { body: { path } }),
    onSuccess: () => client.invalidateQueries({ queryKey: keys.projects }),
  });
}

// Move a project to another folder of the workspace; resolves to it
export function useRenameProject() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ path, to }: { path: string; to: string }) =>
      call('patch', '/projects/{project}', { path: { project: path }, body: { path: to } }),
    onSuccess: () => client.invalidateQueries({ queryKey: keys.projects }),
  });
}

// Update a project made with an older GBKFIT, beside a copy of it as it
// was; all that was read is read again
export function useMigrateProject() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (project: string) => call('post', '/migrations', { body: { project } }),
    onSuccess: () => client.invalidateQueries(),
  });
}

// Delete a project and all its files
export function useDeleteProject() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async (path: string) => {
      await call('delete', '/projects/{project}', { path: { project: path } });
    },
    onSuccess: () => client.invalidateQueries({ queryKey: keys.projects }),
  });
}

// The notes of a project: the text of its README.md ('' if it has none)
export function useNotes(project: string | null) {
  return useQuery({
    queryKey: ['notes', project ?? ''],
    enabled: project !== null,
    queryFn: () =>
      readText(`${project}/README.md`).catch((error: unknown) => {
        if (error instanceof ApiError && error.info.type === 'not-found') return '';
        throw error;
      }),
  });
}

// Write the notes of a project (its README.md)
export function useSaveNotes(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async (text: string) => {
      await call('put', '/files/{path}', { path: { path: `${project}/README.md` }, body: text });
    },
    // (as written, until read again; the project says whether it has
    // notes)
    onSuccess: (_, text) => {
      client.setQueryData(['notes', project], text);
      return Promise.all([
        client.invalidateQueries({ queryKey: ['notes', project] }),
        client.invalidateQueries({ queryKey: keys.project(project) }),
      ]);
    },
  });
}
