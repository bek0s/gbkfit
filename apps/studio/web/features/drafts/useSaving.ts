// How the edits of a draft are saved, or let go, as the head of its screen
// does (see ScreenHead).
import { useRef } from 'react';
import { isSame } from '@/shared/lib/same';
import type { PieceDraft } from './useDraft';
import { useSavePiece } from './useSavePiece';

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

export function useSaving<T>(
  draft: PieceDraft<T>,
  completion: Completion<T> | null = null,
): Saving {
  const { project, id, piece, value, isEdited, undo, redo, revert, canUndo, canRedo } = draft;
  const saving = useSavePiece(project, id, piece, !draft.isAsSaved);
  const lacking =
    completion !== null && value !== undefined && !isEdited ? completion.lackingOf(value) : 0;
  const shown = useRef(value);
  shown.current = value;
  const save = async () => {
    if (piece === undefined || value === undefined) return;
    const completed = completion?.complete(value) ?? value;
    const has = draft.write(completed);
    if (isSame(has, { content: piece.content, values: piece.values })) return;
    const later = () => (isSame(shown.current, value) ? null : shown.current);
    if (await saving.save(has, later)) draft.settle(value, completed);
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
