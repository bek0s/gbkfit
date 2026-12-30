// The draft of a dataset, which its screen edits: the items, the spectral axis, and the edits for
// the preparation.
import { EMPTY_ITEM, isEmpty, type FileArray, type DatasetItem } from './item';
import { KINDS, type DatasetKind, type KindInfo, type ItemSlot } from './kinds';
import { NO_EDITS, type PrepEdits } from './prepEdits';
import { NO_SPECTRAL, type Spectral } from './spectralAxis';

export interface DatasetDraft {
  // The items by the keys of their slots
  items: Record<string, DatasetItem>;
  spectral: Spectral;
  edits: PrepEdits;
  // The file that shows which pixels the instrument has observed. It belongs to the whole dataset,
  // and has the shape of the data, or for a cube the shape of an image.
  footprint?: FileArray;
}

// The draft before a dataset is read
export const NO_DRAFT: DatasetDraft = { items: {}, spectral: NO_SPECTRAL, edits: NO_EDITS };

export function newDraft(kind: DatasetKind): DatasetDraft {
  return { ...NO_DRAFT, items: Object.fromEntries(KINDS[kind].first.map((k) => [k, EMPTY_ITEM])) };
}

// The file, the array and the plane of the data of each item, as a text. The preparations and the
// selections in the view belong to these data.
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

// The slots of the items that the dataset will have. An empty map is left out if another map has
// data. If all maps are empty, all are kept.
export function usedSlots(info: KindInfo, draft: DatasetDraft): ItemSlot[] {
  const present = presentSlots(info, draft);
  const given = present.filter((slot) => !isEmpty(draft.items[slot.key]));
  return given.length > 0 ? given : present;
}

// The draft with an item replaced. If the item now has errors, from a file or as one value, the
// preparation no longer makes errors from noise.
export function withItem(draft: DatasetDraft, key: string, item: DatasetItem): DatasetDraft {
  const next = withItems(draft, { ...draft.items, [key]: item });
  const { noise, added } = next.edits;
  const areGiven = item.files.error !== undefined || item.errorValue !== null;
  return areGiven && (noise || added !== '')
    ? { ...next, edits: { ...next.edits, noise: false, added: '', seed: '' } }
    : next;
}

// The draft with an item edited. If the item was removed in the meantime, e.g. while a file was
// copied, the draft does not change.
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

// The draft with other items. The spectral axis, the edits and the footprint belong to the data. If
// the data of an item now come from another file or array, or are removed, they are reset, so that
// nothing that was set for one file is applied to another. They stay when an item is added, or when
// another plane of the same array is chosen.
function withItems(draft: DatasetDraft, items: DatasetDraft['items']): DatasetDraft {
  const areOthers = Object.entries(draft.items).some(([key, item]) => {
    const before = item.files.data;
    const after = items[key]?.files.data;
    return before !== undefined && (after?.file !== before.file || after?.array !== before.array);
  });
  return areOthers ? { ...NO_DRAFT, items } : { ...draft, items };
}
