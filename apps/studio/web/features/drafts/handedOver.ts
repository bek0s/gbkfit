// "Save as new" takes time, and the user can edit the piece meanwhile. These later edits are handed
// over to the screen of the new piece, which opens after the save.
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

/**
 * Return the edits for the screen of a piece, or null if there are none. The screen then calls
 * forgetHandedOver.
 */
export const handedOver = <T>(project: string, { folder, name }: PieceId): T | null =>
  isSame([last?.project, last?.piece], [project, { folder, name }]) ? (last!.edited as T) : null;

export function forgetHandedOver(): void {
  last = null;
}
