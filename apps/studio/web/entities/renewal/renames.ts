// A project or a piece of it that is renamed, here or elsewhere: what was read of it is so by
// its new name too, and its screen stays, with its edits.
import { useMutation, useQueryClient, type QueryClient } from '@tanstack/react-query';
import { withProjectMoved } from '@/entities/location/memory';
import { changeMemory } from '@/entities/location/memoryStore';
import { blockMoved } from '@/entities/location/place';
import { pieceKey, piecesKey } from '@/entities/piece/queries';
import { hasValues, isBlockFolder } from '@/entities/project/blockKinds';
import { notesKey, projectChanged, projectKey, projectsKey } from '@/entities/project/queries';
import { fitMoved } from '@/entities/run/queries';
import { call } from '@/shared/api/client';
import type { Piece, RenamedPiece } from '@/shared/api/contract';

/** Move a project to another folder of the workspace; resolves to it. */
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

/** A project was renamed (see also followProjects). Only its index says paths: it is read again. */
export function projectRenamed(client: QueryClient, before: string, project: string): void {
  changeMemory((memory) => withProjectMoved(memory, before, project));
  for (const keyOf of [projectKey, notesKey, piecesKey, pieceKey])
    for (const [[kind, , ...rest], data] of client.getQueriesData({ queryKey: keyOf(before) }))
      client.setQueryData([kind, project, ...rest], data);
  void projectChanged(client, project);
}

/** A piece was renamed, and its values with it, which are so until they are read again. */
export function pieceRenamed(client: QueryClient, project: string, piece: RenamedPiece): void {
  const { folder, name, before } = piece;
  for (const each of hasValues(folder) ? [folder, 'params' as const] : [folder]) {
    const read = client.getQueryData<Piece>(pieceKey(project, each, before));
    client.setQueryData<Piece>(
      pieceKey(project, each, name),
      (now) => now ?? (read && { ...read, name }),
    );
  }
}

/** The same, once the project has it: its screen is by its new name, and so are the runs of a fit. */
export function screenRenamed(client: QueryClient, project: string, piece: RenamedPiece): void {
  const { folder, name, before } = piece;
  if (folder === 'setups') fitMoved(client, project, before, name);
  if (isBlockFolder(folder)) blockMoved(project, { folder, name: before }, name);
}
