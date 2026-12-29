// What the page reads of projects and changes of them (see also renew.ts:
// what a change makes old).
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { call } from '@/shared/api/client';
import type { ProjectSummary } from '@/shared/api/contract';
import { referencesTo, type Reference } from './links';
import { inWorkspace } from './paths';
import { indexOf, type PieceFolder } from './projectIndex';
import { notesKey, projectChanged, projectQuery, projectRenamed, projectsKey } from './renew';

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

// Move a project to another folder of the workspace; resolves to it
export function useRenameProject() {
  const client = useQueryClient();
  return useMutation({
    mutationKey: projectsKey,
    mutationFn: ({ path, to }: { path: string; to: string }) =>
      call('patch', '/projects/{project}', { path: { project: path }, body: { path: to } }),
    onSuccess: ({ path: now }, { path }) => {
      projectRenamed(client, path, now);
      return client.invalidateQueries({ queryKey: projectsKey });
    },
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
