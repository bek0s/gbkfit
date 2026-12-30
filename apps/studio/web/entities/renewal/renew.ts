// Reads the outdated answers about a project again after any change in the project. A new version
// of the index shows what has changed.
import type { Query, QueryClient } from '@tanstack/react-query';
import { dataFilesKey, dataHeadersKey } from '@/entities/dataset/files';
import { isViewOfFiles } from '@/entities/evaluation/queries';
import { checksKey } from '@/entities/piece/checks';
import { pieceKey, piecesKey } from '@/entities/piece/queries';
import { hasValues, SCREEN_FOLDERS } from '@/entities/project/pieceKinds';
import { isIndex, notesKey } from '@/entities/project/queries';
import { runsQuery } from '@/entities/run/queries';
import type { PieceFolder, Project } from '@/shared/api/contract';
import { changesOf } from './changes';
import { DATA, isMadeOf } from './reads';

/**
 * Watch the indexes of the projects, and renew the outdated answers when an index has changed. The
 * returned function stops this.
 */
export function startRenewal(client: QueryClient): () => void {
  const last = new WeakMap<Query, Project>();
  return client.getQueryCache().subscribe((event) => {
    if (event.type !== 'updated' || event.action.type !== 'success') return;
    const { query } = event;
    if (!isIndex(query.queryKey)) return;
    const before = last.get(query);
    const now = query.state.data as Project;
    last.set(query, now);
    if (before !== undefined && before !== now) renew(client, query.queryKey[1], before, now);
  });
}

function renew(client: QueryClient, project: string, before: Project, now: Project): void {
  const ask = (queryKey: readonly unknown[]) => void client.invalidateQueries({ queryKey });
  if (before.revision !== now.revision) {
    ask(notesKey(project));
    ask(checksKey(project));
  }

  const { written, gone } = changesOf(before, now);
  for (const { folder, name } of written) ask(pieceKey(project, folder, name));
  // The screen of a deleted piece keeps its content while it is open
  for (const { folder, name } of gone)
    client.removeQueries({ queryKey: pieceKey(project, folder, name), type: 'inactive' });
  const changed = [...written, ...gone];
  const folders = new Set(changed.map(({ folder }) => folder));
  for (const folder of folders) ask(piecesKey(project, folder));
  // The answer for a galaxy or a lens contains its values
  for (const { folder, name } of changed)
    if (folder === 'params')
      for (const owner of SCREEN_FOLDERS.filter(hasValues)) ask(pieceKey(project, owner, name));
  // The runs of a renamed fit have the new name
  if (gone.some(({ folder }) => folder === 'setups')) ask(runsQuery(project).queryKey);

  const sources = new Set<PieceFolder | typeof DATA>(folders);
  if (before.data_revision !== now.data_revision) {
    sources.add(DATA);
    ask(dataFilesKey);
    ask(dataHeadersKey);
    void client.invalidateQueries({ predicate: ({ queryKey }) => isViewOfFiles(queryKey) });
  }

  // Answers that the server has computed from the changed pieces. Those on the screen are read
  // again. The others are removed, so that no screen starts with old values.
  const made = {
    predicate: ({ queryKey }: Pick<Query, 'queryKey'>) => isMadeOf(queryKey, project, sources),
  };
  client.removeQueries({ ...made, type: 'inactive' });
  void client.invalidateQueries(made);
}
