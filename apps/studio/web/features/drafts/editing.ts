// A block of the project being edited: its options as saved, as edited
// (with a history, see useEdits), and how they are saved (see
// useSaveBlocks) or reverted, as the head of its screen does (see
// SaveControls).
import { hashKey, useMutation, useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef } from 'react';
import { isObject, type Defs, type Options } from '@/entities/library/schema';
import { areSeveral, usersOf } from '@/entities/project/links';
import { freeName } from '@/entities/project/names';
import { useStudio, type SharedAnswer } from '@/entities/project/studio';
import {
  keys,
  useBlockPath,
  useCreateBlock,
  usePiece,
  useProject,
  useReadBlocks,
  useSchema,
  useUpdateBlock,
} from '@/shared/api/queries';
import { useEdits } from './history';

// The saving of the edits of a screen
export interface Saving {
  dirty: boolean;
  // Of what is as its file has it, how many values its file lacks: a save
  // writes the defaults that the page shows of them
  lacking?: number;
  saving: boolean;
  saveError: Error | null;
  // (fails as saveError says)
  save: () => Promise<void>;
  revert: () => void;
  // (of an editor with a history)
  undo?: () => void;
  redo?: () => void;
  canUndo?: boolean;
  canRedo?: boolean;
}

export interface EditedBlock extends Saving {
  path: string;
  // The options as edited (as saved until edited; undefined: not read)
  options: Options | undefined;
  error: Error | null;
  // Change them: to others, or to a change of those shown
  set: (options: Options) => void;
  edit: (change: (options: Options) => Options) => void;
  // Complete them with what follows from them: saved with them, but not
  // an edit (none to undo, nor to save)
  complete: (change: (options: Options) => Options) => void;
  // Write them as they are shown (nothing, if the file has them so)
  save: () => Promise<void>;
  // The schema of the library, and the blocks of the project by folder
  defs: Defs | undefined;
  blocks: Record<string, string[]>;
}

export function useEditedBlock(project: string, folder: string, name: string): EditedBlock {
  const path = useBlockPath(project, folder, name);
  const piece = usePiece(path);
  const schema = useSchema();
  const info = useProject(project);
  const saved = isObject(piece.data) ? piece.data : undefined;
  const edits = useEdits(saved);
  const draft = edits.value;
  const saving = useSaveBlocks(project, [{ folder, name, saved }], draft !== null);
  const written = draft === null || JSON.stringify(draft) === JSON.stringify(saved);
  const dirty = !written && JSON.stringify(draft) !== JSON.stringify(edits.completed);
  useUnsaved(dirty);
  return {
    path,
    options: draft ?? saved,
    error: piece.error ?? schema.error,
    dirty,
    set: edits.set,
    edit: (change) => edits.set((current) => change(current ?? saved ?? {})),
    complete: edits.complete,
    save: async () => {
      if (written) return;
      if (await saving.save([draft])) edits.settle(draft);
    },
    revert: () => edits.set(null),
    undo: edits.undo,
    redo: edits.redo,
    canUndo: edits.canUndo,
    canRedo: edits.canRedo,
    saving: saving.isPending,
    saveError: saving.error,
    defs: schema.data?.$defs as Defs | undefined,
    blocks: info.data?.pieces ?? {},
  };
}

// The saving of the edits of blocks of a project that are one on their
// screen (e.g. a galaxy and its params block), of their contents
// (undefined: of a block that there is none of): those that differ from
// their files are written, or made. If any is not as it was when the edits
// started (edited), the user is asked first: to write over it, or to open
// the screen again as they are now; it is not saved unless written over.
// If several others use them, the user is asked where the edits go first
// (see drafts/SharedBlockDialog): saved as new blocks, under a free
// name to be typed, their screen opens in the place of this one.
export function useSaveBlocks(
  project: string,
  blocks: { folder: string; name: string; saved: Options | undefined }[],
  edited: boolean,
) {
  const { askChanged, askShared, goToNew, reopen, setUnnamed } = useStudio();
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
    return askShared({ folder, name, users, locksRuns: isChanged && folder !== 'fitters' });
  };

  const saveHere = async (contents: (Options | undefined)[]) => {
    const files = await read(blocks);
    if (
      files.some(
        (file, i) => !same(file.content, base.current[i]) && !same(file.content, contents[i]),
      )
    ) {
      const answer = await askChanged();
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
      else if (content !== undefined && !same(content, file.content))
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
    setUnnamed({ folder, name: free });
    goToNew(async () => ({ kind: 'block', folder, name: free }), true);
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
      const to = await ask(!same(contents[0], blocks[0].saved));
      return to !== null && write(contents, to);
    },
    isPending: saving.isPending,
    error: saving.error,
  };
}

// Whether two contents are the same, whatever the order of their options
export const same = (a: Options | undefined, b: Options | undefined) =>
  hashKey([a]) === hashKey([b]);

// Whether a screen has edits not saved: leaving it (another screen, or
// the page) asks first
export function useUnsaved(unsaved: boolean) {
  const { setUnsaved } = useStudio();
  useEffect(() => {
    setUnsaved(unsaved);
    if (!unsaved) return;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener('beforeunload', warn);
    return () => {
      window.removeEventListener('beforeunload', warn);
      setUnsaved(false);
    };
  }, [unsaved, setUnsaved]);
}
