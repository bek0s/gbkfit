// The changes of the files of an item.
import type { DataArray } from '@/shared/api/contract';
import { arrayRef, sameImages } from './arrays';
import { ROLES, type FileArray, type DatasetItem, type Role } from './item';
import type { Arrays } from './resolved';

// The options that belong to the file of each role. They are reset when the file or its array
// changes.
const UNSAID: Record<Role, Partial<DatasetItem>> = {
  data: { unit: '' },
  error: { errorKind: null, errorValue: null },
  mask: { maskKind: null },
};

// An item with another file for a role, or without one. A file of errors replaces the single error.
export function withFile(item: DatasetItem, role: Role, file: FileArray | undefined): DatasetItem {
  const { [role]: _gone, ...others } = item.files;
  return { ...item, ...UNSAID[role], files: file ? { ...others, [role]: file } : others };
}

// An item with a single error for all values, as typed. It replaces the file of errors.
export function withErrorValue(item: DatasetItem, value: string): DatasetItem {
  return { ...withFile(item, 'error', undefined), errorValue: value };
}

// The reference to an array of a file. If another array, e.g. the data, has the same images, the
// same plane is chosen.
export function fileArray(
  file: string,
  inFile: DataArray[],
  array: DataArray,
  like: { array?: DataArray; plane?: number },
): FileArray {
  const plane = sameImages(like.array, array) ? like.plane : undefined;
  return { file, array: arrayRef(inFile, array), ...(plane !== undefined && { plane }) };
}

// An item with another image for one of its files. When the plane of the data changes, the errors
// and the mask follow if they have the same images and were on the same plane.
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
