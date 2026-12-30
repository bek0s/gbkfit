// An item of a dataset, as its screen edits it: a cube, a flux map or a moment map. The data, the
// errors and the mask are arrays of FITS files in the workspace.
import type { DataArray } from '@/shared/api/contract';

export type Role = 'data' | 'error' | 'mask';
/** The meaning of the values in a file of errors, e.g. variances. */
export type ErrorKind = NonNullable<DataArray['error_kind']>;
export type MaskKind = 'valid' | 'invalid';

export const ROLES: { role: Role; title: string }[] = [
  { role: 'data', title: 'Data' },
  { role: 'error', title: 'Errors' },
  { role: 'mask', title: 'Mask' },
];

export const ERROR_KINDS: { kind: ErrorKind; title: string; text: string }[] = [
  { kind: 'sigma', title: 'σ', text: 'Standard deviations' },
  { kind: 'variance', title: 'σ²', text: 'Variances' },
  { kind: 'inverse_variance', title: '1/σ²', text: 'Inverse variances' },
];

// What the pixels of a mask that are not 0 mean, and the text for the row of the mask
export const MASK_KINDS: { kind: MaskKind; text: string; fact: string }[] = [
  { kind: 'valid', text: 'Valid pixels', fact: '≠ 0 valid' },
  { kind: 'invalid', text: 'Invalid pixels', fact: '≠ 0 invalid' },
];

// An array of a file in the workspace
export interface FileArray {
  file: string;
  // The name of the array, or its index if the name is not unique; undefined for a file that was
  // just chosen
  array?: string | number;
  // The index of the image if the array has several, from 0; undefined until the user has chosen it
  plane?: number;
}

export interface DatasetItem {
  files: Partial<Record<Role, FileArray>>;
  // A single error for all values, as typed; it replaces a file of errors
  errorValue: string | null;
  // The meaning of the values in the file of errors, and of the pixels of the mask that are not 0;
  // null to use what the headers say
  errorKind: ErrorKind | null;
  maskKind: MaskKind | null;
  // The unit of the data, as typed; empty to use the unit in the header
  unit: string;
}

export const EMPTY_ITEM: DatasetItem = {
  files: {},
  errorValue: null,
  errorKind: null,
  maskKind: null,
  unit: '',
};

// Whether an item has neither files nor an error
export function isEmpty({ files, errorValue }: DatasetItem): boolean {
  return Object.keys(files).length === 0 && errorValue === null;
}
