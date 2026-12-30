// The save, undo and revert actions of a draft, for the head of its screen (see ScreenHead).
import { useRef } from 'react';
import { isSame } from '@/shared/lib/same';
import type { PieceDraft } from './useDraft';
import { useSavePiece } from './useSavePiece';

export interface Saving {
  dirty: boolean;
  // The number of values that the file of an unedited piece lacks. The page shows defaults for
  // them, and a save writes the defaults.
  lacking: number;
  saving: boolean;
  saveError: Error | null;
  // Save the value shown. Nothing is written if the file already has this value. A failure is in
  // `saveError`.
  save: () => Promise<void>;
  revert: () => void;
  undo: () => void;
  redo: () => void;
  canUndo: boolean;
  canRedo: boolean;
}

// What a save adds to an incomplete value, e.g. the defaults of its parameters; and how many values
// are missing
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
    const later = () => {
      const now = shown.current;
      return now === undefined || isSame(now, value) ? null : (completion?.complete(now) ?? now);
    };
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
