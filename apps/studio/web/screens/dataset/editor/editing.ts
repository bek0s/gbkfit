// Where the edit of a dataset begins.
import type { Draft } from '@/entities/dataset/draft';

// Its draft as it is saved, and as the editor shows it first
export interface Editing {
  saved: Draft;
  shown: Draft;
}

interface HandedOver {
  project: string;
  name: string;
  editing: Editing;
}

// A new dataset that was edited while it was being saved: its own screen, which then opens,
// goes on with these edits, and forgets them here
let last: HandedOver | null = null;

export function handOver(edited: HandedOver): void {
  last = edited;
}

export const handedOver = (project: string, name: string): Editing | null =>
  last?.project === project && last.name === name ? last.editing : null;

export function forgetHandedOver(): void {
  last = null;
}
