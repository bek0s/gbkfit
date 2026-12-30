import type { FileArray, DatasetItem, Role } from '@/entities/dataset/item';
import { NO_ARRAYS, type Arrays } from '@/entities/dataset/resolved';
import type { DataArray } from '@/shared/api/contract';

// What a row reads: the array chosen of a file, every array of that file, and the one
// found, of those
export interface ReadFile {
  chosen: FileArray | undefined;
  inFile: DataArray[] | undefined;
  found: DataArray | undefined;
}

export const readFileOf = (role: Role, item: DatasetItem, { inFile, found }: Arrays): ReadFile => ({
  chosen: item.files[role],
  inFile: inFile[role],
  found: found[role],
});

// The data of an item, as what goes with them sees them: their errors, their mask, the
// footprint, and the other maps
export interface ItemData {
  file: string | undefined;
  // Every array of the file
  arrays: DataArray[];
  // Theirs, and which of its images, of several
  array: DataArray | undefined;
  plane: number | undefined;
}

export function dataOf(
  item: DatasetItem | undefined,
  { inFile, found }: Arrays = NO_ARRAYS,
): ItemData {
  return {
    file: item?.files.data?.file,
    arrays: inFile.data ?? [],
    array: found.data,
    plane: item?.files.data?.plane,
  };
}

// Those of another map of the dataset
export type OtherMap = ItemData & { name: string };
