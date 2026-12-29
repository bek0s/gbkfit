// The edits made to something new while it was being saved: its screen, which then opens, goes
// on with them.
import type { Block } from '@/entities/project/blockKinds';
import { isSame } from '@/shared/lib/same';

interface HandedOver {
  project: string;
  block: Block;
  /** What the screens of its folder edit. */
  edited: unknown;
}

let last: HandedOver | null = null;

export function handOver(edits: HandedOver): void {
  last = edits;
}

/** Those that the screen of a block begins with (null: none), which it then forgets. */
export const handedOver = <T>(project: string, { folder, name }: Block): T | null =>
  isSame([last?.project, last?.block], [project, { folder, name }]) ? (last!.edited as T) : null;

export function forgetHandedOver(): void {
  last = null;
}
