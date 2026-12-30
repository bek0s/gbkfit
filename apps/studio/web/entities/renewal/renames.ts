// Keeps the cache and the screen valid when a project or a piece is renamed, by this tab or
// elsewhere. What was read under the old name is copied to the new name, and the screen stays open
// with its edits.
import { useMutation, useQueryClient, type QueryClient } from '@tanstack/react-query';
import { withProjectMoved } from '@/entities/location/memory';
import { changeMemory } from '@/entities/location/memoryStore';
import { pieceMoved } from '@/entities/location/pageLocation';
import { pieceKey, piecesKey } from '@/entities/piece/queries';
import { hasValues, hasScreen } from '@/entities/project/pieceKinds';
import { notesKey, projectChanged, projectKey, projectsKey } from '@/entities/project/queries';
import { fitMoved } from '@/entities/run/queries';
import { call } from '@/shared/api/client';
import type { Piece, RenamedPiece } from '@/shared/api/contract';

/** Move a project to another folder of the workspace. The call resolves to the moved project. */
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

/**
 * Called after a project was renamed (see also followProjects). Its index is read again, because
 * the index has paths with the name of the project.
 */
export function projectRenamed(client: QueryClient, before: string, project: string): void {
  changeMemory((memory) => withProjectMoved(memory, before, project));
  for (const keyOf of [projectKey, notesKey, piecesKey, pieceKey])
    for (const [[kind, , ...rest], data] of client.getQueriesData({ queryKey: keyOf(before) }))
      client.setQueryData([kind, project, ...rest], data);
  void projectChanged(client, project);
}

/**
 * Called after a piece was renamed. Its values are renamed with it. The copied answers are shown
 * until they are read again.
 */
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

/**
 * Called when the index of the project has the new name. The screen and the runs of a fit then get
 * the new name.
 */
export function screenRenamed(client: QueryClient, project: string, piece: RenamedPiece): void {
  const { folder, name, before } = piece;
  if (folder === 'setups') fitMoved(client, project, before, name);
  if (hasScreen(folder)) pieceMoved(project, { folder, name: before }, name);
}
