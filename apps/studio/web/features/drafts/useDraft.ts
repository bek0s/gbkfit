// The draft of a piece: the value that a screen edits, as saved and as edited, with its undo
// history. The value is the options of the piece, and for a galaxy or a lens also the values of its
// parameters.
import { useEffect, useMemo, useState } from 'react';
import { usePiece } from '@/entities/piece/queries';
import type { PieceId } from '@/entities/project/pieceKinds';
import type { Piece, PieceContent } from '@/shared/api/contract';
import { isSame } from '@/shared/lib/same';
import { useUnsaved } from '@/shared/lib/unsaved';
import { forgetHandedOver, handedOver } from './handedOver';
import { useHistory, type EditState } from './useHistory';

// How the edited value is read from a piece, and written to it
export interface DraftForm<T> {
  read: (piece: PieceContent) => T;
  write: (value: T) => PieceContent;
}

export interface PieceDraft<T> extends EditState<T> {
  project: string;
  id: PieceId;
  // The piece in the project, and its value; undefined until the piece is read
  piece: Piece | undefined;
  saved: T | undefined;
  // Return the content of the piece for a value
  write: (value: T) => PieceContent;
  // Whether the draft has unsaved edits
  isEdited: boolean;
  // Why the piece could not be read; null if it was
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
