// The draft of a dataset together with the descriptions of its files: which arrays are found, and
// which ones the user still has to choose.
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
  // The slots of the items of the dataset; empty until the library's schema is read
  slots: ItemSlot[];
  draft: DatasetDraft;
  // The arrays of each item, by its key
  arrays: Record<string, Arrays>;
  footprint: Footprint;
}

export interface Resolved extends DraftArrays {
  // The reading of the data of the first item
  reading: Reading;
}

// The arrays in the files of an item
export interface Arrays {
  // The array of each role; undefined until the file is described and the array is chosen
  found: Partial<Record<Role, DataArray>>;
  // All arrays in the file of each role
  inFile: Partial<Record<Role, DataArray[]>>;
  // The record of the preparation of the data file; null if there is none, undefined until the file
  // is described
  preparation?: PreparationRecord | null;
  // Why the file of a role cannot be described
  errors: Partial<Record<Role, string>>;
  // Whether the descriptions belong to the present options. A file is read again when the spectral
  // axis or the unit changes.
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

// The arrays of an item. `known` gives the description of a file by its path.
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

// The array of a file that is most likely the data: the first with the right number of axes, and,
// if possible, with a single image
function likeliestData(arrays: DataArray[], ndim: number): DataArray | undefined {
  const fitting = arrays.filter((a) => kept(a).length === ndim);
  return fitting.find((a) => imagesOf(a).length === 0) ?? fitting[0] ?? arrays[0];
}

// The chosen array of a file, or its only array. If there are several, the user must choose one. A
// guess could take the data as their own errors, and the fit would be wrong without a warning.
function chosenArray({ array }: FileArray, inFile: DataArray[]): DataArray | undefined {
  if (array === undefined) return inFile.length === 1 ? inFile[0] : undefined;
  return inFile.find((a) => (typeof array === 'number' ? a.index : a.name) === array);
}

// Whether the user still has to choose one of several arrays of a file
export function arrayToChoose(
  file: FileArray | undefined,
  inFile: DataArray[] | undefined,
): boolean {
  return (
    file !== undefined && file.array === undefined && inFile !== undefined && inFile.length > 1
  );
}

// Whether the user still has to choose one of several images of the found array
export function planeToChoose(file: FileArray | undefined, found: DataArray | undefined): boolean {
  return file !== undefined && file.plane === undefined && imagesOf(found).length > 0;
}

// Whether the description of a file of the draft is still being read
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

// The subject of a view that shows an array of an item. Without a reading the file is read as its
// headers say.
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

// The kind of the values in the file of errors: the chosen one, or the one in the header. For
// example, STAT in files of MUSE has variances, and IVAR in files of MaNGA has inverse variances.
// null if neither says it. The kind is never guessed from the name of the array.
export function errorKindOf(item: DatasetItem, arrays: Arrays): ErrorKind | null {
  return item.errorKind ?? arrays.found.error?.error_kind ?? null;
}

// What the pixels of the mask that are not 0 mean: the chosen meaning, or the one in the header,
// e.g. bad values in files of MaNGA. Otherwise they are valid values, as in the library.
export function maskKindOf(item: DatasetItem, arrays: Arrays): MaskKind {
  return item.maskKind ?? arrays.found.mask?.mask_kind ?? 'valid';
}

// The record of the preparation of the files of a dataset, from the file of its first data. null if
// there is none or it cannot be read, undefined until the file is described.
export function preparationOf({
  draft,
  arrays,
}: Pick<Resolved, 'draft' | 'arrays'>): PreparationRecord | null | undefined {
  const key = Object.keys(draft.items).find((each) => draft.items[each].files.data !== undefined);
  if (key === undefined) return null;
  const { errors, preparation } = arrays[key] ?? NO_ARRAYS;
  return errors.data === undefined ? preparation : null;
}
