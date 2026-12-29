// How the edits of a draft are saved, or let go, as the head of its screen
// does (see ScreenHead).
import { isSame } from '@/shared/lib/same';
import type { Draft } from './useDraft';
import { useSaveBlocks } from './useSaveBlocks';

export interface Saving {
  dirty: boolean;
  // Of what is as its file has it, how many values its file lacks: a save
  // writes the defaults that the page shows of them
  lacking: number;
  saving: boolean;
  saveError: Error | null;
  // Write what is shown (nothing, if the files have it so; fails as
  // saveError says)
  save: () => Promise<void>;
  revert: () => void;
  undo: () => void;
  redo: () => void;
  canUndo: boolean;
  canRedo: boolean;
}

// What a save adds to a value that lacks something (e.g. the defaults of its
// parameters), and how much it lacks
export interface Completion<T> {
  complete: (value: T) => T;
  lackingOf: (value: T) => number;
}

export function useSaving<T>(draft: Draft<T>, completion: Completion<T> | null = null): Saving {
  const { project, blocks, value, isEdited, undo, redo, revert, canUndo, canRedo } = draft;
  const saving = useSaveBlocks(project, blocks, !draft.isAsSaved);
  const lacking =
    completion !== null && value !== undefined && !isEdited ? completion.lackingOf(value) : 0;
  const save = async () => {
    if (value === undefined) return;
    const completed = completion?.complete(value) ?? value;
    const contents = draft.write(completed);
    if (blocks.every(({ saved }, i) => isSame(contents[i], saved))) return;
    if (await saving.save(contents)) draft.settle(value, completed);
  };
  return {
    dirty: isEdited || lacking > 0,
    lacking,
    saving: saving.isPending,
    saveError: saving.error,
    save,
    revert,
    undo,
    redo,
    canUndo,
    canRedo,
  };
}
