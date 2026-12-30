// The preparation of the files of a dataset: what prep is asked for, the dataset of the files
// that it wrote, and the draft that its record gives back.
import { inProject } from '@/entities/project/paths';
import type {
  DataArray,
  PreparationRecord,
  PreparationTask,
  PreparedFiles,
} from '@/shared/api/contract';
import type { Options } from '@/shared/lib/options';
import { arrayRef, kept } from './arrays';
import type { DatasetDraft } from './draft';
import type { FileArray, DatasetItem } from './item';
import { KINDS, type KindInfo } from './kinds';
import {
  dataFiles,
  draftOfDataset,
  errorKindOption,
  fileArrayOf,
  maskKindOption,
  planeOption,
} from './options';
import {
  cropRegion,
  hasEdits,
  keptValues,
  NO_EDITS,
  typedRangeOf,
  type PrepEdits,
  type TypedRange,
  type ValueEdits,
} from './prepEdits';
import { errorKindOf, maskKindOf, NO_ARRAYS, type Arrays, type Resolved } from './resolved';
import { NO_SPECTRAL, spectralOfOptions, spectralOptions } from './spectralAxis';
import { integerOf, typedNumber } from './typed';

// ---------------------------------------------------------------------------
// What prep is asked for

// Whether a draft needs prep to be a dataset: only its edits do, as a cube of wavelengths is
// made one of velocities by the rest of its dataset
export function needsPrep({ slots, draft }: Resolved): boolean {
  return hasEdits(
    draft.edits,
    slots.map((slot) => slot.key),
  );
}

// What prep makes the errors of a draft from, if its edits have it make them: the noise of
// each channel or the noise added, of a cube or an image without errors
export function errorsMadeFrom({
  kind,
  slots,
  draft,
}: Pick<Resolved, 'kind' | 'slots' | 'draft'>): 'noise' | 'added' | null {
  const item = draft.items[slots[0]?.key];
  if (kind === 'moments' || !item || item.files.error !== undefined || item.errorValue !== null)
    return null;
  if (draft.edits.added.trim()) return 'added';
  return kind === 'cube' && draft.edits.noise ? 'noise' : null;
}

export interface PrepRequest {
  task: PreparationTask;
  options: Options;
}

// What prepares the files of a draft, which has no error
export function prepRequest(resolved: Resolved): PrepRequest {
  const { kind, slots, draft, arrays, footprint } = resolved;
  const { edits } = draft;
  const { task } = KINDS[kind];
  const first = arrays[slots[0].key]?.found.data;
  const shape = first ? kept(first) : [0, 0, 0];
  const region = cropRegion(edits, shape);
  const common = {
    roi_spat: region && [region[0], region[1] + 1, region[2], region[3] + 1],
    ccl_lcount: integerOf(edits.regions),
    ccl_pcount: integerOf(edits.pixels),
    ccl_lratio: typedNumber(edits.ratio),
    minify: edits.minify,
    nanpad: integerOf(edits.pad),
    dtype: 'float32',
    file_f: prepFile(draft.footprint, footprint.found, footprint.inFile),
  };
  const items = slots.map(({ key }) =>
    itemRequest(draft.items[key], arrays[key] ?? NO_ARRAYS, edits, key),
  );
  if (kind === 'moments') return { task, options: { ...common, ...listed(items) } };
  const [item] = items;
  const added = item.file_e === null ? typedNumber(edits.added) : null;
  const options = {
    ...common,
    ...item,
    ...(added !== null && { add_noise: added, seed: integerOf(edits.seed) }),
  };
  if (kind === 'image') return { task, options };
  const channels = typedRangeOf(edits.channels, shape[2]);
  return {
    task,
    options: {
      ...options,
      roi_spec: channels && [channels[0], channels[1] + 1],
      spectral: spectralOptions(draft.spectral, first),
      noise_error: edits.noise && item.file_e === null && added === null,
    },
  };
}

// The options of prep of one item
function itemRequest(item: DatasetItem, arrays: Arrays, edits: PrepEdits, key: string) {
  const { found, inFile } = arrays;
  const [below, above] = keptValues(edits, key);
  const errors = item.errorValue === null ? item.files.error : undefined;
  const file_e = prepFile(errors, found.error, inFile.error);
  return {
    file_d: prepFile(item.files.data, found.data, inFile.data),
    file_e,
    file_m: prepFile(item.files.mask, found.mask, inFile.mask),
    error_kind: (file_e && errorKindOf(item, arrays)) ?? 'sigma',
    mask_kind: maskKindOf(item, arrays),
    unit: item.unit.trim() || null,
    clip_min: below,
    clip_max: above,
    sclip_sigma: typedNumber(edits.values[key]?.sigma ?? ''),
  };
}

// The options of prep of several items: a list of what each has, or null where none has any,
// but for the kinds of the errors and of the masks, which are one for all of them
function listed(items: ReturnType<typeof itemRequest>[]) {
  const list = <T>(of: (item: (typeof items)[number]) => T | null) => {
    const each = items.map(of);
    return each.some((value) => value !== null) ? each : null;
  };
  return {
    file_d: items.map((item) => item.file_d),
    file_e: list((item) => item.file_e),
    file_m: list((item) => item.file_m),
    error_kind: items.find((item) => item.file_e !== null)?.error_kind ?? 'sigma',
    mask_kind: items.find((item) => item.file_m !== null)?.mask_kind ?? 'valid',
    unit: list((item) => item.unit),
    clip_min: list((item) => item.clip_min),
    clip_max: list((item) => item.clip_max),
    sclip_sigma: list((item) => item.sclip_sigma),
  };
}

// A file as prep takes it: its path, or its path and its array if it has others or several
// images; null for none
function prepFile(
  file: FileArray | undefined,
  found: DataArray | undefined,
  inFile: DataArray[] = [],
): string | Options | null {
  if (file === undefined || found === undefined) return null;
  return inFile.length === 1 && file.plane === undefined
    ? file.file
    : { file: file.file, hdu: arrayRef(inFile, found), ...planeOption(file) };
}

// ---------------------------------------------------------------------------
// The dataset of the files that prep wrote

// Its options, given the files of each of its items. Their errors are standard deviations, or
// the one value of the item stays, and a prepared cube has velocities in its header.
export function preparedOptions(
  { kind, slots, draft }: Resolved,
  prepared: readonly PreparedFiles[],
  project: string,
): Options {
  const { type } = KINDS[kind];
  const fileOf = (path: string | null) => path && inProject(path, project);
  const items = slots.map(({ key }, i): [string, Options] => {
    const { data, error, mask } = prepared[i];
    const { errorValue } = draft.items[key];
    return [
      key,
      given({
        data: fileOf(data),
        error: fileOf(error) ?? (errorValue === null ? null : Number(errorValue)),
        mask: fileOf(mask),
      }),
    ];
  });
  const footprint = given({ footprint: fileOf(prepared[0].footprint) });
  return kind === 'moments'
    ? { type, ...Object.fromEntries(items), ...footprint }
    : { type, ...items[0][1], ...footprint };
}

const given = (options: Options): Options =>
  Object.fromEntries(Object.entries(options).filter(([, value]) => value !== null));

// Its draft, without edits: the headers of its files state velocities
export function draftOfPrepared(
  { slots, draft }: Resolved,
  prepared: readonly PreparedFiles[],
): DatasetDraft {
  const fileOf = (path: string): FileArray => ({ file: path, array: 0 });
  const items = slots.map(({ key }, i): [string, DatasetItem] => {
    const { data, error, mask } = prepared[i];
    const files = {
      data: fileOf(data),
      ...(error !== null && { error: fileOf(error) }),
      ...(mask !== null && { mask: fileOf(mask) }),
    };
    const errorValue = error === null ? draft.items[key].errorValue : null;
    return [key, { files, errorValue, errorKind: 'sigma', maskKind: 'valid', unit: '' }];
  });
  const { footprint } = prepared[0];
  return {
    items: Object.fromEntries(items),
    spectral: NO_SPECTRAL,
    edits: NO_EDITS,
    footprint: footprint === null ? undefined : fileOf(footprint),
  };
}

// ---------------------------------------------------------------------------
// The record of a preparation, whose files are relative to the workspace

// The draft that a dataset of prepared files was made from: the original files, and the edits
// that made it. The dataset gives its items: of moment maps, which map each file is.
export function draftOfPreparation(
  info: KindInfo,
  dataset: Options,
  record: PreparationRecord,
  project: string,
): DatasetDraft {
  const { options } = record;
  const saved = draftOfDataset(info, dataset, project);
  const items: DatasetDraft['items'] = {};
  const values: Record<string, ValueEdits> = {};
  for (const [key, file] of Object.entries(dataFiles(info, dataset, project))) {
    // Its place in the lists that prep has of several items
    const i = info.kind === 'moments' ? record.files.findIndex(({ data }) => data === file) : 0;
    if (i < 0) continue;
    const ownOption = (name: string): unknown => {
      const value = options[name];
      return Array.isArray(value) && info.kind === 'moments' ? value[i] : value;
    };
    items[key] = itemOfRecord(ownOption, saved.items[key]);
    values[key] = {
      below: textOf(ownOption('clip_min')),
      above: textOf(ownOption('clip_max')),
      sigma: textOf(ownOption('sclip_sigma')),
    };
  }
  return {
    items,
    spectral: spectralOfOptions(options.spectral),
    footprint: fileArrayOf(options.file_f),
    edits: {
      x: rangeAt(options.roi_spat, 0),
      y: rangeAt(options.roi_spat, 2),
      channels: rangeAt(options.roi_spec, 0),
      values,
      regions: textOf(options.ccl_lcount),
      pixels: textOf(options.ccl_pcount),
      ratio: textOf(options.ccl_lratio),
      minify: options.minify === true,
      pad: textOf(options.nanpad),
      noise: options.noise_error === true,
      added: textOf(options.add_noise),
      seed: textOf(options.seed),
    },
  };
}

// An item of a record, given what it has of each option, and the item as its dataset has it,
// which states the one value of its errors, and its unit where prep was not given one
function itemOfRecord(ownOption: (name: string) => unknown, saved: DatasetItem): DatasetItem {
  const files: DatasetItem['files'] = {};
  for (const [role, name] of [
    ['data', 'file_d'],
    ['error', 'file_e'],
    ['mask', 'file_m'],
  ] as const) {
    const file = fileArrayOf(ownOption(name));
    if (file !== undefined) files[role] = file;
  }
  const unit = ownOption('unit');
  return {
    files,
    errorValue: files.error === undefined ? saved.errorValue : null,
    errorKind: errorKindOption(ownOption('error_kind')),
    maskKind: maskKindOption(ownOption('mask_kind')),
    unit: typeof unit === 'string' ? unit : saved.unit,
  };
}

const textOf = (value: unknown): string => (typeof value === 'number' ? String(value) : '');

// A range of prep, which ends before its end, as the first and the last are typed
function rangeAt(value: unknown, from: number): TypedRange {
  const [first, end] = Array.isArray(value) ? value.slice(from, from + 2) : [];
  return typeof first === 'number' && typeof end === 'number'
    ? [String(first), String(end - 1)]
    : ['', ''];
}

// The original files of a preparation, each once
export function originalsOf(record: PreparationRecord): string[] {
  const files = ['file_d', 'file_e', 'file_m'].flatMap((name) =>
    [record.options[name]].flat().flatMap((value) => fileArrayOf(value)?.file ?? []),
  );
  return [...new Set(files)];
}

// The files that a preparation wrote
export function preparedFilesOf(record: PreparationRecord): string[] {
  return record.files.flatMap((files) => Object.values(files).filter((path) => path !== null));
}
