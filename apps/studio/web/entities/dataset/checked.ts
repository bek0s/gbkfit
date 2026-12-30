// The datasets of a project as they are saved and as the server checked them, for a list.
import type { DatasetCheck, DatasetFile } from '@/shared/api/contract';
import type { Problem } from '@/shared/lib/problems';
import { usedSlots, type DatasetDraft } from './draft';
import { ROLES, type DatasetItem, type Role } from './item';
import type { KindInfo } from './kinds';
import { isWhole, libraryProblems, draftProblems } from './problems';
import { isReading, NO_FOOTPRINT, type Arrays, type DraftArrays } from './resolved';

interface CheckedDataset extends DraftArrays {
  // None until it is checked
  problems: Problem[];
  // Whether prep wrote the file of its first data; undefined until it is checked
  isPrepared: boolean | undefined;
}

/** A dataset of the project, by the draft of it, with what its check found (if it has come). */
export function checkedDataset(
  info: KindInfo,
  draft: DatasetDraft,
  check: DatasetCheck | undefined,
): CheckedDataset {
  const files = new Map(check?.files.map((file) => [file.option.join('.'), file]));
  // The options of a dataset of one item are those of the item
  const optionOf = (key: string, role: Role) => (info.kind === 'moments' ? `${key}.${role}` : role);
  const items = Object.entries(draft.items);
  const dataset: DraftArrays = {
    kind: info.kind,
    slots: usedSlots(info, draft),
    draft,
    arrays: Object.fromEntries(
      items.map(([key, item]) => [key, arraysIn(item, (role) => files.get(optionOf(key, role)))]),
    ),
    footprint: draft.footprint ? foundIn(files.get('footprint')) : NO_FOOTPRINT,
  };
  const [first] = items.find(([, item]) => item.files.data !== undefined) ?? [];
  return {
    ...dataset,
    problems: isReading(dataset)
      ? []
      : [
          ...draftProblems(dataset),
          ...(isWhole(dataset) ? libraryProblems(dataset, check?.problems ?? []) : []),
        ],
    isPrepared: first === undefined ? false : files.get(optionOf(first, 'data'))?.is_prepared,
  };
}

// The arrays of an item, of the files of its options
function arraysIn(item: DatasetItem, fileOf: (role: Role) => DatasetFile | undefined): Arrays {
  const arrays: Arrays = { found: {}, inFile: {}, errors: {}, current: true };
  for (const { role } of ROLES) {
    if (item.files[role] === undefined) continue;
    const { found, inFile, error, current } = foundIn(fileOf(role));
    arrays.found[role] = found;
    arrays.inFile[role] = inFile;
    arrays.errors[role] = error;
    arrays.current &&= current;
  }
  return arrays;
}

const foundIn = (file: DatasetFile | undefined) => ({
  found: file?.array ?? undefined,
  inFile: file?.array ? [file.array] : [],
  error: file?.problem ?? undefined,
  current: file !== undefined,
});
