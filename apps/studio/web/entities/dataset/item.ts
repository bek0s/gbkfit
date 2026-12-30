// An item of a dataset as its screen edits it: a cube, a flux map or a moment map, with its
// errors and its mask, each an array of a FITS file of the workspace.
import type { DataArray } from '@/shared/api/contract';

export type Role = 'data' | 'error' | 'mask';
/** What the values of errors are. */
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

// What a mask marks where it is not 0, and how a row of the mask says it
export const MASK_KINDS: { kind: MaskKind; text: string; fact: string }[] = [
  { kind: 'valid', text: 'Valid pixels', fact: '≠ 0 valid' },
  { kind: 'invalid', text: 'Invalid pixels', fact: '≠ 0 invalid' },
];

// An array of a file of the workspace
export interface FileArray {
  file: string;
  // By its name, or by its index if it has none of its own; none for a file just chosen
  array?: string | number;
  // Which image of an array of several, from 0; none while it is to be chosen
  plane?: number;
}

export interface DatasetItem {
  files: Partial<Record<Role, FileArray>>;
  // One error for all the values, as typed, instead of a file of errors
  errorValue: string | null;
  // What the file of errors holds, and what the mask marks where it is not 0; null for what
  // their headers state
  errorKind: ErrorKind | null;
  maskKind: MaskKind | null;
  // The unit of the values of the data, as typed; '' for that of their header
  unit: string;
}

export const EMPTY_ITEM: DatasetItem = {
  files: {},
  errorValue: null,
  errorKind: null,
  maskKind: null,
  unit: '',
};

// Whether nothing is given of an item
export function isEmpty({ files, errorValue }: DatasetItem): boolean {
  return Object.keys(files).length === 0 && errorValue === null;
}
