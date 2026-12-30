// The draft of a dataset that its screen edits: its items, its spectral axis, and the edits
// of prep.
import { EMPTY_ITEM, isEmpty, type FileArray, type DatasetItem } from './item';
import { KINDS, type DatasetKind, type KindInfo, type ItemSlot } from './kinds';
import { NO_EDITS, type PrepEdits } from './prepEdits';
import { NO_SPECTRAL, type Spectral } from './spectralAxis';

export interface DatasetDraft {
  // By the keys of their slots
  items: Record<string, DatasetItem>;
  spectral: Spectral;
  edits: PrepEdits;
  // Where the instrument looked, one file for the dataset: of the shape of its data, or of
  // the sky of a cube
  footprint?: FileArray;
}

// The draft of no dataset, as of one not read yet
export const NO_DRAFT: DatasetDraft = { items: {}, spectral: NO_SPECTRAL, edits: NO_EDITS };

export function newDraft(kind: DatasetKind): DatasetDraft {
  return { ...NO_DRAFT, items: Object.fromEntries(KINDS[kind].first.map((k) => [k, EMPTY_ITEM])) };
}

// What the data of a draft are, as text: the file, the array and the plane of each item. Its
// preparations and the selections of its view are of them.
export const dataKey = ({ items }: DatasetDraft): string =>
  JSON.stringify(
    Object.entries(items).map(([key, { files }]) => [
      key,
      files.data?.file ?? null,
      files.data?.array ?? null,
      files.data?.plane ?? null,
    ]),
  );

// The slots of the items that a draft has, in their order
export function presentSlots(info: KindInfo, draft: DatasetDraft): ItemSlot[] {
  return info.slots.filter((slot) => draft.items[slot.key] !== undefined);
}

// The slots of the items that its dataset is of. A map that nothing is given of is left out
// of it once another has something; while none has, all are in it.
export function usedSlots(info: KindInfo, draft: DatasetDraft): ItemSlot[] {
  const present = presentSlots(info, draft);
  const given = present.filter((slot) => !isEmpty(draft.items[slot.key]));
  return given.length > 0 ? given : present;
}

// A draft with an item given. Errors given of it, by a file or by one value, are instead of
// those that prep would make: of its noise, or of noise added.
export function withItem(draft: DatasetDraft, key: string, item: DatasetItem): DatasetDraft {
  const next = withItems(draft, { ...draft.items, [key]: item });
  const { noise, added } = next.edits;
  const areGiven = item.files.error !== undefined || item.errorValue !== null;
  return areGiven && (noise || added !== '')
    ? { ...next, edits: { ...next.edits, noise: false, added: '', seed: '' } }
    : next;
}

// A draft with one of its items edited; as it is, if that is gone since, as while a file of it
// was copied
export function withItemEdited(
  draft: DatasetDraft,
  key: string,
  edit: (item: DatasetItem) => DatasetItem,
): DatasetDraft {
  const item = draft.items[key];
  return item === undefined ? draft : withItem(draft, key, edit(item));
}

export function withoutDatasetItem(draft: DatasetDraft, key: string): DatasetDraft {
  const { [key]: _gone, ...items } = draft.items;
  return withItems(draft, items);
}

// The spectral axis, the edits and the footprint of a draft are of the data of its items: of
// what their headers leave to say, and of their pixels and channels. They start again as the
// data of an item are another file or array, or go, so that nothing said of one file is taken
// for another. An item added keeps them, and so does another plane of an array, whose header
// and pixels are the same.
function withItems(draft: DatasetDraft, items: DatasetDraft['items']): DatasetDraft {
  const areOthers = Object.entries(draft.items).some(([key, item]) => {
    const before = item.files.data;
    const after = items[key]?.files.data;
    return before !== undefined && (after?.file !== before.file || after?.array !== before.array);
  });
  return areOthers ? { ...NO_DRAFT, items } : { ...draft, items };
}
