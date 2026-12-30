import type { FileArray, DatasetItem, Role } from '@/entities/dataset/item';
import { NO_ARRAYS, type Arrays } from '@/entities/dataset/resolved';
import type { DataArray } from '@/shared/api/contract';

// The file that a row reads: the choice of the user, all arrays in the file, and the chosen array
// among them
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

// The data of an item, for the menus of its errors and its mask, of the footprint, and of the other
// maps
export interface ItemData {
  file: string | undefined;
  // All arrays in the file
  arrays: DataArray[];
  // The array of the data, and the number of its image if it has several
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

// The data of another map of the dataset
export type OtherMap = ItemData & { name: string };
