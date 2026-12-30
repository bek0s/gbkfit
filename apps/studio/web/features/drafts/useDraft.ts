// A draft of a piece of the project: what a screen edits of it (its options;
// of a galaxy or a lens, also the values of its parameters), as saved and as
// edited, with a history.
import { useEffect, useMemo, useState } from 'react';
import { usePiece } from '@/entities/piece/queries';
import type { PieceId } from '@/entities/project/pieceKinds';
import type { Piece, PieceContent } from '@/shared/api/contract';
import { isSame } from '@/shared/lib/same';
import { useUnsaved } from '@/shared/lib/unsaved';
import { forgetHandedOver, handedOver } from './handedOver';
import { useHistory, type EditState } from './useHistory';

// What is edited of a piece, by what it has
export interface DraftForm<T> {
  read: (piece: PieceContent) => T;
  write: (value: T) => PieceContent;
}

export interface PieceDraft<T> extends EditState<T> {
  project: string;
  id: PieceId;
  // The piece as saved, and what is edited of it (undefined: not read)
  piece: Piece | undefined;
  saved: T | undefined;
  // What the piece has, of a value
  write: (value: T) => PieceContent;
  // Whether it has edits not saved
  isEdited: boolean;
  // Why it could not be read
  error: Error | null;
}

export function useDraft<T>(project: string, id: PieceId, form: DraftForm<T>): PieceDraft<T> {
  const { data: piece, error } = usePiece(project, id.folder, id.name);
  const saved = useMemo(() => piece && form.read(piece), [piece, form]);
  const isAlike = (a: T, b: T) => isSame(form.write(a), form.write(b));
  const [edited] = useState(() => handedOver<T>(project, id));
  useEffect(forgetHandedOver, []);
  const edits = useHistory(saved, isAlike, edited);
  const { value, isAsSaved, filled } = edits;
  const isEdited =
    !isAsSaved &&
    value !== undefined &&
    saved !== undefined &&
    !isAlike(value, saved) &&
    (filled === null || !isAlike(value, filled));
  useUnsaved(isEdited);
  return { ...edits, project, id, piece, saved, write: form.write, isEdited, error };
}
