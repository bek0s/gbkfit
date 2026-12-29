// The draft of a dataset that its screen edits: its items, its spectral axis, and the edits
// of prep.
import { EMPTY_ITEM, isEmpty, type FileArray, type Item } from './item';
import { KINDS, type Kind, type KindInfo, type Slot } from './kinds';
import { NO_EDITS, type Edits } from './prepEdits';
import { NO_SPECTRAL, type Spectral } from './spectralAxis';

export interface Draft {
  // By the keys of their slots
  items: Record<string, Item>;
  spectral: Spectral;
  edits: Edits;
  // Where the instrument looked, one file for the dataset: of the shape of its data, or of
  // the sky of a cube
  footprint?: FileArray;
}

// The draft of no dataset, as of one not read yet
export const NO_DRAFT: Draft = { items: {}, spectral: NO_SPECTRAL, edits: NO_EDITS };

export function newDraft(kind: Kind): Draft {
  return { ...NO_DRAFT, items: Object.fromEntries(KINDS[kind].first.map((k) => [k, EMPTY_ITEM])) };
}

// The slots of the items that a draft has, in their order
export function presentSlots(info: KindInfo, draft: Draft): Slot[] {
  return info.slots.filter((slot) => draft.items[slot.key] !== undefined);
}

// The slots of the items that its dataset is of. A map that nothing is given of is left out
// of it once another has something; while none has, all are in it.
export function usedSlots(info: KindInfo, draft: Draft): Slot[] {
  const present = presentSlots(info, draft);
  const given = present.filter((slot) => !isEmpty(draft.items[slot.key]));
  return given.length > 0 ? given : present;
}
