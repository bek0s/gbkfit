// What a change in a project, whoever made it, makes old of what was read of it. The index of
// the project says what changed: as it is read again, that is asked for again.
import type { Query, QueryClient } from '@tanstack/react-query';
import { dataFilesKey, dataHeadersKey } from '@/entities/dataset/files';
import { isViewOfFiles } from '@/entities/evaluation/queries';
import { checksKey } from '@/entities/piece/checks';
import { pieceKey, piecesKey } from '@/entities/piece/queries';
import { BLOCK_FOLDERS, hasValues } from '@/entities/project/blockKinds';
import type { PieceFolder } from '@/entities/project/projectIndex';
import { isIndex, notesKey } from '@/entities/project/queries';
import { runsQuery } from '@/entities/run/queries';
import type { Project } from '@/shared/api/contract';
import { changesOf } from './changes';
import { DATA, isMadeOf } from './reads';

/** Renew what is old by each index as it is read; returns what stops it. */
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
  // What the screen of one that is gone shows stays as long as it does
  for (const { folder, name } of gone)
    client.removeQueries({ queryKey: pieceKey(project, folder, name), type: 'inactive' });
  const changed = [...written, ...gone];
  const folders = new Set(changed.map(({ folder }) => folder));
  for (const folder of folders) ask(piecesKey(project, folder));
  // The values of a galaxy or a lens are read with it
  for (const { folder, name } of changed)
    if (folder === 'params')
      for (const owner of BLOCK_FOLDERS.filter(hasValues)) ask(pieceKey(project, owner, name));
  // The runs of a fit renamed are of its new name
  if (gone.some(({ folder }) => folder === 'setups')) ask(runsQuery(project).queryKey);

  const sources = new Set<PieceFolder | typeof DATA>(folders);
  if (before.data_revision !== now.data_revision) {
    sources.add(DATA);
    ask(dataFilesKey);
    ask(dataHeadersKey);
    void client.invalidateQueries({ predicate: ({ queryKey }) => isViewOfFiles(queryKey) });
  }

  // What the server worked out of these: that on the screen is asked for again, the other is
  // forgotten, so that none shows the old values first
  const made = {
    predicate: ({ queryKey }: Pick<Query, 'queryKey'>) => isMadeOf(queryKey, project, sources),
  };
  client.removeQueries({ ...made, type: 'inactive' });
  void client.invalidateQueries(made);
}
