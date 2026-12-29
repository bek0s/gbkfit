// The saving of the edits of a screen in the project.
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useRef } from 'react';
import { useCreateBlock, useUpdateBlock } from '@/entities/piece/queries';
import { hasValues, type Block } from '@/entities/project/blockKinds';
import { areSeveral, usersOf, type Reference } from '@/entities/project/links';
import { freeName } from '@/entities/project/names';
import { leaveThen, openNew, reopen } from '@/entities/project/place';
import { takenNames } from '@/entities/project/projectIndex';
import { useProject } from '@/entities/project/queries';
import { pieceKey, projectChanged, projectQuery } from '@/entities/project/renew';
import { ANY, ApiError } from '@/shared/api/client';
import type { Piece, PieceContent } from '@/shared/api/contract';
import { isSame } from '@/shared/lib/same';
import { changedElsewhere, sharedBlock, type SharedAnswer } from './questions';

// The saving of the edits of a block (saved: as it is saved; undefined: not
// read). If it is not as it was when the edits started (edited), the user is
// asked first: to write over it, or to open the screen again as it is now; it
// is not saved unless written over. If several others use it, the user is
// asked where the edits go first (see SharedBlockDialog): saved as a new
// block, under a free name to be typed, its screen opens in the place of this
// one.
export function useSaveBlock(
  project: string,
  { folder, name }: Block,
  saved: Piece | undefined,
  edited: boolean,
) {
  const info = useProject(project).data;
  const client = useQueryClient();
  const update = useUpdateBlock(project);
  const create = useCreateBlock(project);
  // (the revision that the edits started from: that saved until then, as the
  // block is read again while there are edits)
  const base = useRef(saved?.revision);
  if (!edited) base.current = saved?.revision;
  const params: Reference[] = hasValues(folder) ? [{ folder: 'params', name }] : [];

  // (also as a program left it that the server does not hear of; one that is
  // gone is not shown as it was)
  const key = pieceKey(project, folder, name);
  const readAgain = () =>
    Promise.all([projectChanged(client, project), client.invalidateQueries({ queryKey: key })]);
  const forget = () => {
    client.removeQueries({ queryKey: key });
    return projectChanged(client, project);
  };

  // Where to save the edits (null: nowhere); isChanged: whether they change
  // the options of the block, or only its values
  const ask = async (isChanged = true): Promise<SharedAnswer | null> => {
    const users = usersOf([{ folder, name }, ...params], info?.links ?? []);
    if (!edited || !areSeveral(users)) return 'all';
    // (the runs of a fit can differ in their fitter, and in their values)
    return sharedBlock.ask({ folder, name, users, locksRuns: isChanged && folder !== 'fitters' });
  };

  const saveHere = async (has: PieceContent) => {
    const write = (basedOn: string) => update.mutateAsync({ folder, name, ...has, basedOn });
    // (it is read before it is edited)
    const written = await write(base.current ?? ANY).catch(async (error: unknown) => {
      const why = error instanceof ApiError ? error.info.type : null;
      if (why !== 'changed' && why !== 'not-found') throw error;
      // (of a project that is gone, that is why)
      if (why === 'not-found') await client.fetchQuery({ ...projectQuery(project), staleTime: 0 });
      const answer = await changedElsewhere.ask(null);
      if (answer === 'reload') {
        await (why === 'changed' ? readAgain() : forget());
        reopen();
      }
      if (answer !== 'overwrite') throw new Error('Not saved: changed elsewhere');
      return why === 'changed' ? write(ANY) : create.mutateAsync({ folder, name, ...has });
    });
    base.current = written.revision;
  };
  const saveAsNew = async (has: PieceContent) => {
    const free = freeName(name, takenNames(info, folder));
    await create.mutateAsync({ folder, name: free, ...has });
    leaveThen(() => openNew({ folder, name: free }), true);
  };
  const saving = useMutation({
    mutationFn: ({ has, to }: { has: PieceContent; to: SharedAnswer }) =>
      (to === 'new' ? saveAsNew : saveHere)(has),
  });

  // Save it where it was answered; whether this block has it now
  const write = async (has: PieceContent, to: SharedAnswer): Promise<boolean> => {
    await saving.mutateAsync({ has, to });
    return to === 'all';
  };
  return {
    ask,
    write,
    save: async (has: PieceContent): Promise<boolean> => {
      const to = await ask(!isSame(has.content, saved?.content));
      return to !== null && write(has, to);
    },
    isPending: saving.isPending,
    error: saving.error,
  };
}
