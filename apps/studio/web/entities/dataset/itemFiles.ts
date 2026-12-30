// The edits of what an item of a dataset is read from.
import type { DataArray } from '@/shared/api/contract';
import { arrayRef, sameImages } from './arrays';
import { ROLES, type FileArray, type DatasetItem, type Role } from './item';
import type { Arrays } from './resolved';

// What is said of the file of each role, which goes with it and with its array
const UNSAID: Record<Role, Partial<DatasetItem>> = {
  data: { unit: '' },
  error: { errorKind: null, errorValue: null },
  mask: { maskKind: null },
};

// An item that reads a role from a file, or from none. A file of errors replaces their
// one value.
export function withFile(item: DatasetItem, role: Role, file: FileArray | undefined): DatasetItem {
  const { [role]: _gone, ...others } = item.files;
  return { ...item, ...UNSAID[role], files: file ? { ...others, [role]: file } : others };
}

// An item with one error for all its values, as typed, which replaces their file
export function withErrorValue(item: DatasetItem, value: string): DatasetItem {
  return { ...withFile(item, 'error', undefined), errorValue: value };
}

// An array chosen of a file, one of those in it: on the image that another array is on, as
// that of the data for their errors, if it has the same images
export function fileArray(
  file: string,
  inFile: DataArray[],
  array: DataArray,
  like: { array?: DataArray; plane?: number },
): FileArray {
  const plane = sameImages(like.array, array) ? like.plane : undefined;
  return { file, array: arrayRef(inFile, array), ...(plane !== undefined && { plane }) };
}

// An item with an image chosen of the array of one of its files. The errors and the mask
// follow the data to theirs where they have the same images, unless they are on another.
export function withPlane(
  item: DatasetItem,
  arrays: Arrays,
  role: Role,
  plane: number,
): DatasetItem {
  const { data } = item.files;
  const files = { ...item.files };
  for (const { role: each } of ROLES) {
    const file = files[each];
    const isFollowing =
      role === 'data' &&
      [undefined, data?.plane].includes(file?.plane) &&
      sameImages(arrays.found.data, arrays.found[each]);
    if (file !== undefined && (each === role || isFollowing)) files[each] = { ...file, plane };
  }
  return { ...item, files };
}
