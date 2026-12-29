// The saving of the edits of a screen in the files of the project.
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useRef } from 'react';
import type { Options } from '@/entities/library/schema';
import { useCreateBlock, useReadBlocks, useUpdateBlock } from '@/entities/piece/queries';
import type { BlockFolder } from '@/entities/project/blockKinds';
import { areSeveral, usersOf } from '@/entities/project/links';
import { freeName } from '@/entities/project/names';
import { leaveThen, openNew, reopen } from '@/entities/project/place';
import { useProject } from '@/entities/project/queries';
import { keys } from '@/shared/api/queries';
import { isSame } from '@/shared/lib/same';
import { changedElsewhere, sharedBlock, type SharedAnswer } from './questions';

// A block, by its folder, and its contents as saved (undefined: there is none
// of it)
interface SavedBlock<Folder> {
  folder: Folder;
  name: string;
  saved: Options | undefined;
}

// The blocks that are one on a screen: the one that it is of first
export type SavedBlocks = [SavedBlock<BlockFolder>, ...SavedBlock<string>[]];

// The saving of the edits of blocks of a project that are one on their
// screen (e.g. a galaxy and its params block), of their contents
// (undefined: of a block that there is none of): those that differ from
// their files are written, or made. If any is not as it was when the edits
// started (edited), the user is asked first: to write over it, or to open
// the screen again as they are now; it is not saved unless written over.
// If several others use them, the user is asked where the edits go first
// (see SharedBlockDialog): saved as new blocks, under a free
// name to be typed, their screen opens in the place of this one.
export function useSaveBlocks(project: string, blocks: SavedBlocks, edited: boolean) {
  const info = useProject(project).data;
  const client = useQueryClient();
  const read = useReadBlocks(project);
  const update = useUpdateBlock();
  const create = useCreateBlock(project);
  // (the contents that the edits started from: those saved until then, as
  // these are read again while there are edits)
  const base = useRef(blocks.map((block) => block.saved));
  if (!edited) base.current = blocks.map((block) => block.saved);
  const [{ folder, name }] = blocks;

  // Where to save the edits (null: nowhere); isChanged: whether they change
  // the first of the blocks, or only those that go with it (e.g. the values
  // of a galaxy)
  const ask = async (isChanged = true): Promise<SharedAnswer | null> => {
    const users = usersOf(blocks, info?.links ?? []);
    if (!edited || !areSeveral(users)) return 'all';
    // (the runs of a fit can differ in their fitter, and in their values)
    return sharedBlock.ask({ folder, name, users, locksRuns: isChanged && folder !== 'fitters' });
  };

  const saveHere = async (contents: (Options | undefined)[]) => {
    const files = await read(blocks);
    if (
      files.some(
        (file, i) => !isSame(file.content, base.current[i]) && !isSame(file.content, contents[i]),
      )
    ) {
      const answer = await changedElsewhere.ask(null);
      if (answer === 'reload') {
        // (one that is gone is not shown as it was)
        for (const file of files)
          if (file.content === undefined) client.removeQueries({ queryKey: keys.piece(file.path) });
        reopen();
      }
      if (answer !== 'overwrite') throw new Error('Not saved: changed elsewhere');
    }
    for (const [i, file] of files.entries()) {
      const content = contents[i] ?? file.content;
      if (content !== undefined && file.content === undefined)
        await create.mutateAsync({ folder: blocks[i].folder, name: blocks[i].name, content });
      else if (content !== undefined && !isSame(content, file.content))
        await update.mutateAsync({ path: file.path, content });
      base.current[i] = content;
    }
  };
  const saveAsNew = async (contents: (Options | undefined)[]) => {
    const free = freeName(
      name,
      blocks.flatMap((block) => info?.pieces[block.folder] ?? []),
    );
    for (const [i, content] of contents.entries())
      if (content !== undefined)
        await create.mutateAsync({ folder: blocks[i].folder, name: free, content });
    leaveThen(() => openNew({ folder, name: free }), true);
  };
  const saving = useMutation({
    mutationFn: ({ contents, to }: { contents: (Options | undefined)[]; to: SharedAnswer }) =>
      (to === 'new' ? saveAsNew : saveHere)(contents),
  });

  // Save them where it was answered; whether these blocks have them now
  const write = async (contents: (Options | undefined)[], to: SharedAnswer): Promise<boolean> => {
    await saving.mutateAsync({ contents, to });
    return to === 'all';
  };
  return {
    ask,
    write,
    save: async (contents: (Options | undefined)[]): Promise<boolean> => {
      const to = await ask(!isSame(contents[0], blocks[0].saved));
      return to !== null && write(contents, to);
    },
    isPending: saving.isPending,
    error: saving.error,
  };
}
