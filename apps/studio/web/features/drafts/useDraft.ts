// A draft of a block of the project: what a screen edits of it (its options;
// of a galaxy or a lens, also the values of its parameters), as saved and as
// edited, with a history.
import { useEffect, useMemo, useState } from 'react';
import { usePiece } from '@/entities/piece/queries';
import type { Block } from '@/entities/project/blockKinds';
import type { Piece, PieceContent } from '@/shared/api/contract';
import { isSame } from '@/shared/lib/same';
import { useUnsaved } from '@/shared/lib/unsaved';
import { forgetHandedOver, handedOver } from './handedOver';
import { useHistory, type Edits } from './useHistory';

// What is edited of a block, by what it has
export interface DraftForm<T> {
  read: (piece: PieceContent) => T;
  write: (value: T) => PieceContent;
}

export interface Draft<T> extends Edits<T> {
  project: string;
  block: Block;
  // The block as saved, and what is edited of it (undefined: not read)
  piece: Piece | undefined;
  saved: T | undefined;
  // What the block has, of a value
  write: (value: T) => PieceContent;
  // Whether it has edits not saved
  isEdited: boolean;
  // Why it could not be read
  error: Error | null;
}

export function useDraft<T>(project: string, block: Block, form: DraftForm<T>): Draft<T> {
  const { data: piece, error } = usePiece(project, block.folder, block.name);
  const saved = useMemo(() => piece && form.read(piece), [piece, form]);
  const isAlike = (a: T, b: T) => isSame(form.write(a), form.write(b));
  const [edited] = useState(() => handedOver<T>(project, block));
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
  return { ...edits, project, block, piece, saved, write: form.write, isEdited, error };
}
