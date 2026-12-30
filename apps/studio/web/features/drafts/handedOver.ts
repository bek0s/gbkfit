// "Save as new" takes time, and the user can edit the piece meanwhile. These later edits are handed
// over to the screen of the new piece, which opens after the save.
import { useEffect, useState } from 'react';
import type { PieceId } from '@/entities/project/pieceKinds';
import { isSame } from '@/shared/lib/same';

interface HandedOver {
  project: string;
  piece: PieceId;
  /** The value that the screen edits, e.g. the options of the piece. */
  edited: unknown;
}

let last: HandedOver | null = null;

export function handOver(edits: HandedOver): void {
  last = edits;
}

function forget(): void {
  last = null;
}

const editsFor = <T>(project: string, { folder, name }: PieceId): T | null =>
  isSame([last?.project, last?.piece], [project, { folder, name }]) ? (last!.edited as T) : null;

/**
 * The edits handed over to the screen of a piece, or null if there are none. Only the screen that
 * opens after the save gets them. A later visit starts from the saved piece.
 */
export function useHandedOver<T>(project: string, piece: PieceId): T | null {
  const [edited] = useState(() => editsFor<T>(project, piece));
  useEffect(forget, []);
  return edited;
}
