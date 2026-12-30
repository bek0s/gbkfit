// A draft of a dataset with its files as the server describes them: which arrays are chosen
// of them, and which are still to be.
import type { DataArray, DataFileSource, PreparationRecord, Reading } from '@/shared/api/contract';
import { imagesOf, kept } from './arrays';
import type { DatasetDraft } from './draft';
import type { DescribedFile } from './files';
import {
  ROLES,
  type ErrorKind,
  type FileArray,
  type DatasetItem,
  type MaskKind,
  type Role,
} from './item';
import type { DatasetKind, ItemSlot } from './kinds';

// A draft and the arrays of its files
export interface DraftArrays {
  kind: DatasetKind;
  // Of the items its dataset is of; none until the library's schema is read
  slots: ItemSlot[];
  draft: DatasetDraft;
  // Of each item, by its key
  arrays: Record<string, Arrays>;
  footprint: Footprint;
}

export interface Resolved extends DraftArrays {
  // How the data of its first item are read
  reading: Reading;
}

// The arrays of the files of an item
export interface Arrays {
  // The array of each role, none until it is described or chosen
  found: Partial<Record<Role, DataArray>>;
  // All the arrays of the file of each role
  inFile: Partial<Record<Role, DataArray[]>>;
  // How the file of the data was prepared: null without a record of it, undefined until it
  // is described
  preparation?: PreparationRecord | null;
  // Why the file of a role cannot be described
  errors: Partial<Record<Role, string>>;
  // Whether every description is of what is given now: a file is read again for another
  // spectral axis or unit
  current: boolean;
}

export const NO_ARRAYS: Arrays = { found: {}, inFile: {}, errors: {}, current: true };

interface Footprint {
  found?: DataArray;
  inFile: DataArray[];
  error?: string;
  current: boolean;
}

export const NO_FOOTPRINT: Footprint = { inFile: [], current: true };

// The arrays of an item, given what is known of a file by its path
export function arraysOf(
  item: DatasetItem,
  known: (path: string) => DescribedFile,
  ndim: number,
): Arrays {
  const arrays: Arrays = { found: {}, inFile: {}, errors: {}, current: true };
  for (const { role } of ROLES) {
    const chosen = item.files[role];
    if (chosen === undefined) continue;
    const { file, error, current } = known(chosen.file);
    if (!current) arrays.current = false;
    if (error) arrays.errors[role] = error;
    if (file === undefined) continue;
    if (role === 'data') arrays.preparation = file.preparation;
    arrays.inFile[role] = file.arrays;
    arrays.found[role] =
      role === 'data' && chosen.array === undefined
        ? likeliestData(file.arrays, ndim)
        : chosenArray(chosen, file.arrays);
  }
  return arrays;
}

export function footprintOf(
  chosen: FileArray | undefined,
  known: (path: string) => DescribedFile,
): Footprint {
  if (chosen === undefined) return NO_FOOTPRINT;
  const { file, error, current } = known(chosen.file);
  const inFile = file?.arrays ?? [];
  return { found: chosenArray(chosen, inFile), inFile, error, current };
}

// The likeliest array of a file for the data: the first with their number of axes, and one
// of several images only if there is no other
function likeliestData(arrays: DataArray[], ndim: number): DataArray | undefined {
  const fitting = arrays.filter((a) => kept(a).length === ndim);
  return fitting.find((a) => imagesOf(a).length === 0) ?? fitting[0] ?? arrays[0];
}

// The array chosen of a file, or the only one of a file just chosen. Of several there is none
// until the user says which: errors that are the data themselves, by a guess, would give a
// wrong fit without a word.
function chosenArray({ array }: FileArray, inFile: DataArray[]): DataArray | undefined {
  if (array === undefined) return inFile.length === 1 ? inFile[0] : undefined;
  return inFile.find((a) => (typeof array === 'number' ? a.index : a.name) === array);
}

// Whether the array of a file is still to be chosen, of several
export function arrayToChoose(
  file: FileArray | undefined,
  inFile: DataArray[] | undefined,
): boolean {
  return (
    file !== undefined && file.array === undefined && inFile !== undefined && inFile.length > 1
  );
}

// Whether the image of the array found of a file is still to be chosen, of several
export function planeToChoose(file: FileArray | undefined, found: DataArray | undefined): boolean {
  return file !== undefined && file.plane === undefined && imagesOf(found).length > 0;
}

// Whether a draft waits for the header of a file it names
export function isReading({ slots, draft, arrays, footprint }: DraftArrays): boolean {
  const isFootprintRead =
    draft.footprint === undefined ||
    footprint.error !== undefined ||
    (footprint.current &&
      (footprint.found !== undefined || arrayToChoose(draft.footprint, footprint.inFile)));
  const areDataRead = slots.every(({ key }) => {
    const { found, errors, current } = arrays[key] ?? NO_ARRAYS;
    const isGiven = draft.items[key].files.data !== undefined;
    return !isGiven || errors.data !== undefined || (found.data !== undefined && current);
  });
  return !isFootprintRead || !areDataRead;
}

// An array of an item to look at, found in its file, read so; null: as its header says
export function arraySourceOf(
  item: DatasetItem,
  arrays: Arrays,
  role: Role,
  reading: Reading | null,
): DataFileSource {
  const { file, plane } = item.files[role]!;
  return {
    kind: 'data-file',
    file,
    array: arrays.found[role]!.index,
    reading: { spectral: {}, ...reading, plane: plane ?? null },
    error_kind: role === 'error' ? (errorKindOf(item, arrays) ?? 'sigma') : null,
  };
}

// What the file of errors holds: as chosen, or as its header states it, as the STAT of MUSE
// does, variances, and the IVAR of MaNGA, inverse variances. Null if neither says: it is
// never guessed, as from the name of the array.
export function errorKindOf(item: DatasetItem, arrays: Arrays): ErrorKind | null {
  return item.errorKind ?? arrays.found.error?.error_kind ?? null;
}

// What the mask marks where it is not 0: as chosen, or as its header states it, as the flags
// of MaNGA do, bad values; else valid values, as the library takes it
export function maskKindOf(item: DatasetItem, arrays: Arrays): MaskKind {
  return item.maskKind ?? arrays.found.mask?.mask_kind ?? 'valid';
}

// How the files of a dataset were prepared, which the file of its first data says: null
// without a record of it, or if that cannot be read, and undefined until it is known
export function preparationOf({
  draft,
  arrays,
}: Pick<Resolved, 'draft' | 'arrays'>): PreparationRecord | null | undefined {
  const key = Object.keys(draft.items).find((each) => draft.items[each].files.data !== undefined);
  if (key === undefined) return null;
  const { errors, preparation } = arrays[key] ?? NO_ARRAYS;
  return errors.data === undefined ? preparation : null;
}
