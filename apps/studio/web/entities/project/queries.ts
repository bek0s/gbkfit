// What the page reads of projects and changes of them, with their keys in its
// cache.
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { ANY, call } from '@/shared/api/client';
import type { ProjectName } from '@/shared/api/contract';
import { keys } from '@/shared/api/queries';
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

// The notes of a project ('' if it has none)
export function useNotes(project: string) {
  return useQuery({
    queryKey: ['notes', project],
    queryFn: () => call('get', '/notes/{project}', { path: { project } }),
  });
}

// Write the notes of a project, over whatever they are now
export function useSaveNotes(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (text: string) =>
      call('put', '/notes/{project}', { path: { project }, body: { text }, basedOn: ANY }),
    // (they are of the revision of the project)
    onSuccess: (notes) => {
      client.setQueryData(['notes', project], notes);
      return client.invalidateQueries({ queryKey: keys.project(project) });
    },
  });
}
