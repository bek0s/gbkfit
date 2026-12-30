// The options of a dataset of the project, from its draft and back. Their files are relative
// to the project, those of a draft to the workspace.
import { inProject, inWorkspace } from '@/entities/project/paths';
import type { DataArray } from '@/shared/api/contract';
import { isObject, type Options } from '@/shared/lib/options';
import { arrayRef } from './arrays';
import type { DatasetDraft } from './draft';
import {
  ERROR_KINDS,
  MASK_KINDS,
  ROLES,
  type ErrorKind,
  type FileArray,
  type DatasetItem,
  type MaskKind,
} from './item';
import { KINDS, type KindInfo } from './kinds';
import { NO_EDITS } from './prepEdits';
import {
  errorKindOf,
  maskKindOf,
  NO_ARRAYS,
  planeToChoose,
  type Arrays,
  type Resolved,
} from './resolved';
import { spectralOfOptions, spectralOptions } from './spectralAxis';

// ---------------------------------------------------------------------------
// From a draft

// The options of the dataset of a draft of its files as they are, without its edits
export function datasetOptions(resolved: Resolved, project: string): Options {
  const { kind, slots, draft, arrays, footprint } = resolved;
  const { type, first } = KINDS[kind];
  const optionsOf = (key: string) =>
    itemOptions(draft.items[key], arrays[key] ?? NO_ARRAYS, project);
  const file = fileOption(draft.footprint, footprint.found, footprint.inFile, project);
  const ofFootprint = file && { footprint: file };
  if (kind === 'moments') {
    const items = slots.map(({ key }) => [key, optionsOf(key)]);
    return { type, ...Object.fromEntries(items), ...ofFootprint };
  }
  const [key] = first;
  const spectral = kind === 'cube' ? spectralOptions(draft.spectral, arrays[key]?.found.data) : {};
  return {
    type,
    ...optionsOf(key),
    ...ofFootprint,
    ...(Object.keys(spectral).length > 0 && { spectral }),
  };
}

// What the file of errors holds and what the mask marks are given where they are not what
// the library takes them as
function itemOptions(item: DatasetItem, arrays: Arrays, project: string): Options {
  const options: Options = {};
  for (const { role } of ROLES) {
    if (role === 'error' && item.errorValue !== null) {
      if (item.errorValue.trim() !== '') options.error = Number(item.errorValue);
      continue;
    }
    const file = fileOption(item.files[role], arrays.found[role], arrays.inFile[role], project);
    if (file !== undefined) options[role] = file;
  }
  const errorKind = errorKindOf(item, arrays);
  const isErrorFile = item.errorValue === null && options.error !== undefined;
  if (isErrorFile && errorKind !== null && errorKind !== 'sigma') options.error_kind = errorKind;
  const maskKind = maskKindOf(item, arrays);
  if (options.mask !== undefined && maskKind !== 'valid') options.mask_kind = maskKind;
  if (item.unit.trim() !== '') options.unit = item.unit.trim();
  return options;
}

// A file as {file, hdu}, and the plane of an array of several images; none while its array
// or its plane is still to be chosen
function fileOption(
  file: FileArray | undefined,
  found: DataArray | undefined,
  inFile: DataArray[] | undefined,
  project: string,
): Options | undefined {
  if (file === undefined || found === undefined || planeToChoose(file, found)) return undefined;
  return {
    file: inProject(file.file, project),
    hdu: arrayRef(inFile ?? [], found),
    ...planeOption(file),
  };
}

export function planeOption({ plane }: FileArray): { plane?: number } {
  return plane === undefined ? {} : { plane };
}

// The options that a draft holds of an item, and of the spectral axis of a cube
const ITEM_OPTIONS = ['data', 'mask', 'error', 'error_kind', 'mask_kind', 'unit'];
const SPECTRAL_OPTIONS = ['kind', 'convention', 'rest', 'unit', 'medium'];

function without(options: unknown, keys: string[]): Options {
  return Object.fromEntries(
    Object.entries(isObject(options) ? options : {}).filter(([key]) => !keys.includes(key)),
  );
}

// The options of a dataset saved again from its draft: those of the draft, and those saved
// that a draft does not hold, as a beam, or world coordinates given in place of those of a
// header. Reference pixels are not kept once prep made its files: a crop moves them.
export function savedAgain(
  info: KindInfo,
  saved: Options,
  options: Options,
  isPrepared: boolean,
): Options {
  const pixels = isPrepared ? ['rpix'] : [];
  if (info.kind === 'moments') {
    const keys = info.slots.map((slot) => slot.key);
    const merged = { ...options, ...without(saved, ['type', 'footprint', ...keys, ...pixels]) };
    for (const key of keys) {
      const item = options[key];
      if (isObject(item)) merged[key] = { ...item, ...without(saved[key], ITEM_OPTIONS) };
    }
    return merged;
  }
  const spectral = {
    ...(isObject(options.spectral) ? options.spectral : {}),
    ...without(saved.spectral, [...SPECTRAL_OPTIONS, ...pixels]),
  };
  return {
    ...options,
    ...without(saved, ['type', 'footprint', 'spectral', ...ITEM_OPTIONS, ...pixels]),
    ...(Object.keys(spectral).length > 0 && { spectral }),
  };
}

// ---------------------------------------------------------------------------
// To a draft

// The draft of a dataset of the project as it is, without edits
export function draftOfDataset(info: KindInfo, options: Options, project: string): DatasetDraft {
  const pathOf = (path: string) => inWorkspace(path, project);
  const given: [string, unknown][] =
    info.kind === 'moments'
      ? info.slots.map(({ key }) => [key, options[key]])
      : [[info.first[0], options]];
  const items = given.flatMap(([key, item]): [string, DatasetItem][] =>
    isObject(item) ? [[key, itemOfOptions(item, pathOf)]] : [],
  );
  return {
    items: Object.fromEntries(items),
    spectral: spectralOfOptions(options.spectral),
    edits: NO_EDITS,
    footprint: fileArrayOf(options.footprint, pathOf),
  };
}

function itemOfOptions(options: Options, pathOf: (path: string) => string): DatasetItem {
  const files: DatasetItem['files'] = {};
  for (const { role } of ROLES) {
    const file = fileArrayOf(options[role], pathOf);
    if (file !== undefined) files[role] = file;
  }
  return {
    files,
    errorValue: typeof options.error === 'number' ? String(options.error) : null,
    errorKind: errorKindOption(options.error_kind) ?? 'sigma',
    maskKind: maskKindOption(options.mask_kind),
    unit: typeof options.unit === 'string' ? options.unit : '',
  };
}

// The file of an option of a dataset or of prep, a path or {file, hdu, plane}, given where
// its path is in the workspace
export function fileArrayOf(
  value: unknown,
  pathOf: (path: string) => string = (path) => path,
): FileArray | undefined {
  if (typeof value === 'string') return { file: pathOf(value), array: 0 };
  if (!isObject(value)) return undefined;
  const { file, hdu = 0, plane } = value;
  if (typeof file !== 'string' || (typeof hdu !== 'string' && typeof hdu !== 'number'))
    return undefined;
  return { file: pathOf(file), array: hdu, ...(typeof plane === 'number' && { plane }) };
}

export function errorKindOption(value: unknown): ErrorKind | null {
  return ERROR_KINDS.find(({ kind }) => kind === value)?.kind ?? null;
}

export function maskKindOption(value: unknown): MaskKind {
  return MASK_KINDS.find(({ kind }) => kind === value)?.kind ?? 'valid';
}

// The file of the data of each item of a dataset, by the key of its item
export function dataFiles(
  info: KindInfo,
  options: Options,
  project: string,
): Record<string, string> {
  const { items } = draftOfDataset(info, options, project);
  return Object.fromEntries(
    Object.entries(items).flatMap(([key, { files }]) =>
      files.data ? [[key, files.data.file]] : [],
    ),
  );
}
