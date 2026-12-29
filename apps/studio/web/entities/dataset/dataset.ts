// The model of a dataset of the Studio, without React: its kinds, the
// draft that the dataset screen edits (its items, the spectral axis and
// the edits of prep), what a draft still needs before it can be a
// dataset, and the conversions between a draft and what the server takes
// and gives (the options of a dataset, of a job of prep, and the record of
// a preparation).
//
// A dataset holds items: a cube, a flux map, or moment maps (one item per
// map). An item is a file of data, with its errors (a file, or one value)
// and its mask, each an array of a FITS file.
import {
  memberOf,
  optionTitle,
  propertiesOf,
  requiredOf,
  resolve,
  type Defs,
  type Schema,
} from '@/entities/library/schema';
import type { ArrayInfo, ArrayProblem, LineRest, Medium } from '@/shared/api/contract';
import type {
  ErrorKind,
  MapSource,
  Reading,
  SpectralKindOption,
  SpectralOptions,
  Velocity,
} from '@/shared/api/queries';
import { grouped, significant } from '@/shared/lib/format';
import type { Problem } from '@/shared/lib/problems';
import { unitText } from '@/shared/lib/units';
import { arrayRef, imagesOf, kept, sameImages } from './arrays';

export type Kind = 'cube' | 'moments' | 'image';
export type Role = 'data' | 'error' | 'mask';
type MaskKind = 'valid' | 'invalid';
type Colours = 'sequential' | 'median' | 'zero';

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

// What a mask marks where it is not 0 (see the library's mask_kind), and
// how a row of the mask says it
export const MASK_KINDS: { kind: MaskKind; text: string; fact: string }[] = [
  { kind: 'valid', text: 'Valid pixels', fact: '≠ 0 valid' },
  { kind: 'invalid', text: 'Invalid pixels', fact: '≠ 0 invalid' },
];

// A place for an item in a dataset of a kind: its key in the options of
// the dataset (moment maps) or in the draft, its title (of a moment map,
// the library's), the quantity the page names a moment map by if it has
// one, and how the colours of its map run
export interface Slot {
  key: string;
  title: string;
  quantity?: string;
  colours: Colours;
}

// The tasks of prep of the files of each kind (see gbkfit.tasks.prep)
type PrepTask = 'prep_pixel_spectra' | 'prep_pixel_moments' | 'prep_pixel_brightness';

interface KindFacts {
  kind: Kind;
  // The type of the dataset in GBKFIT (its title is the library's: see
  // useDatasetTitle), and the task of prep of its files
  type: string;
  task: PrepTask;
  // The number of axes of its data
  ndim: 2 | 3;
  // The items a new dataset starts with
  first: string[];
}

// A kind with the slots of its items, in their order (see kindInfo)
export interface KindInfo extends KindFacts {
  slots: Slot[];
}

export const KINDS: Record<Kind, KindFacts> = {
  cube: {
    kind: 'cube',
    type: 'pixel_spectra',
    task: 'prep_pixel_spectra',
    ndim: 3,
    first: ['cube'],
  },
  image: {
    kind: 'image',
    type: 'pixel_brightness',
    task: 'prep_pixel_brightness',
    ndim: 2,
    first: ['brightness'],
  },
  moments: {
    kind: 'moments',
    type: 'pixel_moments',
    task: 'prep_pixel_moments',
    ndim: 2,
    first: ['moment0', 'moment1', 'moment2'],
  },
};

// The slot of the one item of a cube or a flux map (that of the map by the
// name the library's dataset has for it: the server gives its values by
// it, see useDatasetMap)
const ONE_ITEM: Record<Exclude<Kind, 'moments'>, Slot> = {
  cube: { key: 'cube', title: 'Cube', colours: 'sequential' },
  image: { key: 'brightness', title: 'Flux', colours: 'sequential' },
};

// The quantities of the first moment maps, and how the colours of their
// maps run (those of the others, around zero)
const MOMENT_QUANTITIES: Record<string, { quantity: string; colours: Colours }> = {
  moment0: { quantity: 'Intensity', colours: 'sequential' },
  moment1: { quantity: 'Velocity', colours: 'median' },
  moment2: { quantity: 'Dispersion', colours: 'sequential' },
};

// A kind with the slots of its items. Those of moment maps are the data
// items of the library's dataset of moments (see dataItemsOf), in its
// order and with its titles.
export function kindInfo(kind: Kind, defs: Defs): KindInfo {
  if (kind !== 'moments') return { ...KINDS[kind], slots: [ONE_ITEM[kind]] };
  const slots = dataItemsOf(memberOf(defs, 'dataset', KINDS.moments.type), defs).map(
    ([key, node]): Slot => {
      const title = optionTitle(node, key);
      const named = MOMENT_QUANTITIES[key];
      return { key, title, quantity: named?.quantity, colours: named?.colours ?? 'zero' };
    },
  );
  return { ...KINDS.moments, slots };
}

// The options of a type of dataset (its schema) that each hold a data
// item, in its order: those whose value is the record of the files of one
// (the library's DataFiles: its data, their errors, mask...), e.g. the
// maps of a dataset of moments
function dataItemsOf(type: Schema | undefined, defs: Defs): [string, Schema][] {
  const forms = (node: Schema) =>
    ((node.anyOf as Schema[] | undefined) ?? [node]).map((form) => resolve(form, defs));
  return Object.entries(propertiesOf(type)).filter(([, node]) =>
    forms(node).some((form) => requiredOf(form).includes('data')),
  );
}

export function kindOfType(type: unknown): Kind | undefined {
  return (Object.keys(KINDS) as Kind[]).find((kind) => KINDS[kind].type === type);
}

// The title of a slot in a sentence or a heading ("Moment 1 · Velocity")
export function slotTitle(slot: Slot): string {
  return slot.quantity ? `${slot.title} · ${slot.quantity}` : slot.title;
}

// The name of a slot among those of its dataset: its quantity, or else
// its title ("Velocity", "Moment 3")
export function slotName(slot: Slot): string {
  return slot.quantity ?? slot.title;
}

// ---------------------------------------------------------------------------
// The draft

// An array of a file of the workspace: by its name, or by its index if it
// has none of its own; none for a file just chosen (see chosenArray). Of
// an array of several images (see imagesOf), which of them, from 0 (none:
// to be chosen)
export interface FileArray {
  file: string;
  array?: string | number;
  plane?: number;
}

export interface Item {
  files: Partial<Record<Role, FileArray>>;
  // One error for all the values (as typed), instead of a file of errors
  errorValue: string | null;
  // What the file of errors holds (null: as its header states, if it does)
  errorKind: ErrorKind | null;
  // What the mask marks where it is not 0 (null: as its header states)
  maskKind: MaskKind | null;
  // The unit of the values of the data, instead of their BUNIT (as typed;
  // '': that of the header)
  unit: string;
}

export const EMPTY_ITEM: Item = {
  files: {},
  errorValue: null,
  errorKind: null,
  maskKind: null,
  unit: '',
};

// The spectral axis of a cube, as the user gives it: what its values are
// where its header gives it a type FITS does not define (e.g. CALIFA's
// WAVELENGTH: never taken from its name, see SpectralKind), the
// convention of velocities a header leaves ambiguous, and the line (and
// the redshift it is seen at) that makes channels of wavelengths or
// frequencies velocities
export interface Spectral {
  kind: SpectralKind | null;
  convention: Velocity | null;
  line: string;
  unit: string;
  redshift: string;
  // The unit of the axis, where its header gives none or one that is not
  // valid ('' : that of the header; see the library's SpectralAxis.unit)
  axisUnit: string;
  // The medium of the wavelengths of optical velocities, where the header
  // does not state it (AIRORVAC): that of the dataset or of the record of
  // its preparation, kept as it is (no field sets it)
  medium: Medium | null;
}

export const NO_SPECTRAL: Spectral = {
  kind: null,
  convention: null,
  line: '',
  unit: '',
  redshift: '',
  axisUnit: '',
  medium: null,
};

// What the values of a spectral axis whose header gives it a type FITS
// does not define can be said to be (see the library's SpectralKind; the
// screens have their titles from the schema, see useAxisChoices)
export type SpectralKind = SpectralKindOption;

// A choice of an option of a spectral axis, with its title (see
// useAxisChoices)
export type AxisChoice = { value: string; title: string };

// (one given that the library has not, it says so)
function spectralKindOption(value: unknown): SpectralKind | null {
  return typeof value === 'string' ? (value as SpectralKind) : null;
}

// A range typed (the first and the last, inclusive; blank: open)
export type Range = [string, string];

// The edits of the values of an item (blank: none)
export interface ValueEdits {
  below: string;
  above: string;
  sigma: string;
}

export const NO_VALUE_EDITS: ValueEdits = { below: '', above: '', sigma: '' };

// The edits that prep makes (blank: none). Pixels and channels count from
// 0, as the map and the spectrum show them.
export interface Edits {
  x: Range;
  y: Range;
  channels: Range;
  values: Record<string, ValueEdits>;
  regions: string;
  pixels: string;
  ratio: string;
  minify: boolean;
  pad: string;
  // Errors from the noise of each channel (of a cube without a file of
  // errors)
  noise: boolean;
  // Gaussian noise added (its dispersion, as typed; blank: none), whose
  // dispersion is then the errors, and the seed of its random numbers (of
  // a cube or an image without a file of errors; e.g. a simulation without
  // noise)
  added: string;
  seed: string;
}

export const NO_EDITS: Edits = {
  x: ['', ''],
  y: ['', ''],
  channels: ['', ''],
  values: {},
  regions: '',
  pixels: '',
  ratio: '',
  minify: false,
  pad: '',
  noise: false,
  added: '',
  seed: '',
};

export interface Draft {
  items: Record<string, Item>;
  spectral: Spectral;
  edits: Edits;
  // Where the instrument looked, one file for the dataset (see the
  // library's DatasetGrid): of the shape of its data, or of the sky of a
  // cube
  footprint?: FileArray;
}

// The draft of no dataset (e.g. of one not read yet): no items
export const NO_DRAFT: Draft = { items: {}, spectral: NO_SPECTRAL, edits: NO_EDITS };

export function newDraft(kind: Kind): Draft {
  return {
    items: Object.fromEntries(KINDS[kind].first.map((key) => [key, EMPTY_ITEM])),
    spectral: NO_SPECTRAL,
    edits: NO_EDITS,
  };
}

// The slots of the items a draft has, in their order
export function presentSlots(info: KindInfo, draft: Draft): Slot[] {
  return info.slots.filter((slot) => draft.items[slot.key] !== undefined);
}

// Those of the items the dataset is of: a map that nothing is given of is
// left out of it, once another map has something (while none has, all)
export function usedSlots(info: KindInfo, draft: Draft): Slot[] {
  const present = presentSlots(info, draft);
  const given = present.filter((slot) => !isEmpty(draft.items[slot.key]));
  return given.length > 0 ? given : present;
}

// Whether nothing is given of an item
export function isEmpty({ files, errorValue }: Item): boolean {
  return Object.keys(files).length === 0 && errorValue === null;
}

// ---------------------------------------------------------------------------
// The arrays of the files of an item, as the server describes them

export interface Arrays {
  // The array of each role (undefined until described, or chosen: see
  // chosenArray)
  found: Partial<Record<Role, ArrayInfo>>;
  // All the arrays of the file of each role
  inFile: Partial<Record<Role, ArrayInfo[]>>;
  // Why the file of a role cannot be described
  errors: Partial<Record<Role, string>>;
  // Whether every description is of the inputs given (the spectral axis
  // as said): one being read again for others is not
  current: boolean;
}

export const NO_ARRAYS: Arrays = { found: {}, inFile: {}, errors: {}, current: true };

// What the server said of a file (see useDescriptions): its arrays, why it
// cannot be described, and whether that is of the inputs given now
interface Described {
  arrays?: ArrayInfo[];
  error?: string;
  current: boolean;
}

export function arraysOf(item: Item, described: (path: string) => Described, ndim: number): Arrays {
  const arrays: Arrays = { found: {}, inFile: {}, errors: {}, current: true };
  for (const { role } of ROLES) {
    const chosen = item.files[role];
    if (chosen === undefined) continue;
    const { arrays: inFile, error, current } = described(chosen.file);
    if (!current) arrays.current = false;
    if (error) arrays.errors[role] = error;
    if (inFile === undefined) continue;
    arrays.inFile[role] = inFile;
    arrays.found[role] =
      role === 'data' && chosen.array === undefined
        ? likeliestData(inFile, ndim)
        : chosenArray(chosen, inFile);
  }
  return arrays;
}

// The footprint of a draft as the server describes its file: its array
// (see chosenArray), the arrays of its file, why it cannot be described,
// and whether that is of the inputs given
interface Footprint {
  found?: ArrayInfo;
  inFile: ArrayInfo[];
  error?: string;
  current: boolean;
}

export const NO_FOOTPRINT: Footprint = { inFile: [], current: true };

export function footprintOf(
  file: FileArray | undefined,
  described: (path: string) => Described,
): Footprint {
  if (file === undefined) return NO_FOOTPRINT;
  const { arrays: inFile = [], error, current } = described(file.file);
  return { found: chosenArray(file, inFile), inFile, error, current };
}

// The likeliest array of a file for the data: the first with their number
// of axes (one of several images, only if there is no other)
function likeliestData(arrays: ArrayInfo[], ndim: number): ArrayInfo | undefined {
  const fitting = arrays.filter((a) => kept(a).length === ndim);
  return fitting.find((a) => imagesOf(a).length === 0) ?? fitting[0] ?? arrays[0];
}

// The array chosen of a file; of one just chosen, its only one. Of
// several, none until the user says which (never a guess: errors that are
// the data themselves would give a wrong fit without a word)
function chosenArray({ array }: FileArray, inFile: ArrayInfo[]): ArrayInfo | undefined {
  if (array === undefined) return inFile.length === 1 ? inFile[0] : undefined;
  return inFile.find((a) => (typeof array === 'number' ? a.index : a.name) === array);
}

// Whether the array of a file described is still to be chosen of several
function toChoose(file: FileArray | undefined, inFile: ArrayInfo[] | undefined): boolean {
  return (
    file !== undefined && file.array === undefined && inFile !== undefined && inFile.length > 1
  );
}

// The map of the data of an item, to read it (its array found)
export function dataMap(item: Item, arrays: Arrays): MapSource {
  const { file, plane } = item.files.data!;
  return { path: file, hdu: arrays.found.data!.index, plane };
}

// Whether the image of the array of a file (found), of several, is still
// to be chosen
export function planeToChoose(file: FileArray | undefined, found: ArrayInfo | undefined): boolean {
  return file !== undefined && file.plane === undefined && imagesOf(found).length > 0;
}

// An array chosen of a file (one of inFile): on the image that another is
// on (that of the data, for their errors), if it has the same images
export function fileArray(
  file: string,
  inFile: ArrayInfo[],
  array: ArrayInfo,
  like: { array?: ArrayInfo; plane?: number },
): FileArray {
  const plane = sameImages(like.array, array) ? like.plane : undefined;
  return { file, array: arrayRef(inFile, array), ...(plane !== undefined ? { plane } : {}) };
}

// An item with an image chosen of the array of a file of it. Of the data:
// their errors and mask, of the same images, follow it, unless they are
// on another
export function withPlane(item: Item, arrays: Arrays, role: Role, plane: number): Item {
  const { data } = item.files;
  const files = { ...item.files };
  for (const { role: each } of ROLES) {
    const file = files[each];
    const follows =
      role === 'data' &&
      [undefined, data?.plane].includes(file?.plane) &&
      sameImages(arrays.found.data, arrays.found[each]);
    if (file !== undefined && (each === role || follows)) files[each] = { ...file, plane };
  }
  return { ...item, files };
}

// What the file of errors holds: as chosen, or else as its header states
// it (see ArrayInfo.holds: e.g. STAT of MUSE, variances; IVAR of MaNGA,
// inverse variances); null if neither says: the user says, it is never
// guessed (e.g. from the name of the array)
export function errorKindOf(item: Item, arrays: Arrays): ErrorKind | null {
  return item.errorKind ?? arrays.found.error?.holds ?? null;
}

// What the mask marks with values other than 0: as chosen, or else as its
// header states it (see ArrayInfo.marks: e.g. the flags of MaNGA, not 0
// where values are bad), or else, as the library takes it, valid values
export function maskKindOf(item: Item, arrays: Arrays): MaskKind {
  return item.maskKind ?? arrays.found.mask?.marks ?? 'valid';
}

// ---------------------------------------------------------------------------
// The spectral axis

type Spectrum = 'wavelength' | 'frequency';

// The units of the rest of a line offered, by what the axis is (those of
// the units of an axis offered)
export const LINE_UNITS: Record<Spectrum, string[]> = {
  wavelength: ['Angstrom', 'nm', 'um', 'm'],
  frequency: ['GHz', 'MHz', 'kHz', 'Hz'],
};

// Whether the channels of an array are of wavelengths or frequencies,
// which a rest makes velocities, as the library reads them (see the
// server's ArrayInfo.spectral_quantity; null: velocities, or no spectral
// axis that can be read)
export function spectrumOf(array: ArrayInfo | undefined): Spectrum | null {
  const quantity = array?.spectral_quantity;
  return quantity === 'wavelength' || quantity === 'frequency' ? quantity : null;
}

// What the values of a spectral axis, the first and the last as the header
// writes them, span in a unit given to them, from the lowest: velocities
// in km/s, whatever the unit, and the others in it
export function axisRange(values: ArrayInfo['spectral_values'], unit: string): string | undefined {
  if (!values) return undefined;
  const isVelocity = unit === 'km/s' || unit === 'm/s';
  const scale = unit === 'm/s' ? 1e-3 : 1;
  const [first, last] = values.map((value) => value * scale).sort((a, b) => a - b);
  const text = (value: number) =>
    Math.abs(value) >= 1000 ? grouped(value) : significant(value, 4);
  return `${text(first)} to ${text(last)} ${isVelocity ? 'km/s' : unitText(unit)}`;
}

// Whether two arrays have the same axes: their pixels, and what their
// headers say of them
export function sameAxes(a: ArrayInfo, b: ArrayInfo): boolean {
  const near = (p: number[] | null | undefined, q: number[] | null | undefined) =>
    (p ?? []).length === (q ?? []).length &&
    (p ?? []).every((x, i) => Math.abs(x - q![i]) <= 1e-6 * Math.abs(x));
  return (
    JSON.stringify([a.shape, a.axes, a.axis_units]) ===
      JSON.stringify([b.shape, b.axes, b.axis_units]) && near(a.spectral_values, b.spectral_values)
  );
}

// The rest of the spectral axis as GBKFIT takes it (e.g. '6628.43
// Angstrom'): the line at its redshift, if a line is typed
export function restOf(spectral: Spectral): string | null {
  const line = numberOf(spectral.line);
  const z = numberOf(spectral.redshift) ?? 0;
  if (line === null || !(line > 0) || !Number.isFinite(z) || !spectral.unit) return null;
  const isFrequency = LINE_UNITS.frequency.includes(spectral.unit);
  const rest = isFrequency ? line / (1 + z) : line * (1 + z);
  return `${Number(rest.toPrecision(10))} ${spectral.unit}`;
}

// The lines of the catalogue that a spectral axis takes, each with its
// rest in a unit of the axis, one of those asked for (see useLines), as
// the rest of a line is typed: 8 digits, within 0.015 km/s
export function catalogueRests(lines: LineRest[], unit: string): { name: string; rest: string }[] {
  return lines.flatMap(({ name, values }) => {
    const value = values[unit];
    return typeof value === 'number' ? [{ name, rest: String(Number(value.toPrecision(8))) }] : [];
  });
}

// The line of the catalogue whose rest a typed rest is, if any
export function catalogueLineOf(
  rests: { name: string; rest: string }[],
  line: string,
): string | null {
  const value = numberOf(line);
  return rests.find(({ rest }) => Number(rest) === value)?.name ?? null;
}

// The spectral axis of the option spectral of a dataset, or of prep,
// which takes it alike (its rest as GBKFIT writes it, '6628.43 Angstrom')
function spectralOfOptions(options: unknown): Spectral {
  const spectral = (options !== null && typeof options === 'object' ? options : {}) as Record<
    string,
    unknown
  >;
  const text = (value: unknown) => (typeof value === 'string' ? value : null);
  const [line = '', unit = ''] = text(spectral.rest)?.trim().split(/\s+/, 2) ?? [];
  return {
    kind: spectralKindOption(spectral.kind),
    convention: text(spectral.convention) as Velocity | null,
    line,
    unit,
    redshift: '',
    axisUnit: text(spectral.unit) ?? '',
    medium: text(spectral.medium) as Medium | null,
  };
}

// The option spectral of a dataset of a cube, and of prep, of the spectral
// axis of a draft: a rest only of channels of wavelengths or frequencies
// (see spectrumOf), of the array of its data
function spectralOptions(spectral: Spectral, data: ArrayInfo | undefined): SpectralOptions {
  const rest = spectrumOf(data) !== null ? restOf(spectral) : null;
  return {
    ...(rest !== null ? { rest } : {}),
    ...(spectral.convention !== null ? { convention: spectral.convention } : {}),
    ...(spectral.kind !== null ? { kind: spectral.kind } : {}),
    ...(spectral.axisUnit ? { unit: spectral.axisUnit } : {}),
    ...(spectral.medium !== null ? { medium: spectral.medium } : {}),
  };
}

// ---------------------------------------------------------------------------
// Numbers typed

// A number typed: null if blank, NaN if not a number
function numberOf(text: string): number | null {
  return text.trim() === '' ? null : Number(text);
}

function integerOf(text: string): number | null {
  const number = numberOf(text);
  return number === null ? null : Math.round(number);
}

// A range typed, from 0 and inclusive, within an axis of a size (null: the
// whole axis)
export function rangeOf([first, last]: Range, size: number): [number, number] | null {
  if (first.trim() === '' && last.trim() === '') return null;
  return [numberOf(first) ?? 0, numberOf(last) ?? size - 1];
}

// A range typed made whole numbers within the axis, the first before the
// last (a blank end stays blank)
export function clampRange([first, last]: Range, size: number): Range {
  const clamp = (text: string) => {
    const number = numberOf(text);
    return number === null || Number.isNaN(number)
      ? null
      : Math.min(size - 1, Math.max(0, Math.round(number)));
  };
  const [a, b] = [clamp(first), clamp(last)];
  const [low, high] = a !== null && b !== null && a > b ? [b, a] : [a, b];
  return [low === null ? first : String(low), high === null ? last : String(high)];
}

// The region of the crop (x0, x1, y0, y1, inclusive; null: none)
export function cropRegion(
  edits: Edits,
  [nx, ny]: number[],
): [number, number, number, number] | null {
  const x = rangeOf(edits.x, nx);
  const y = rangeOf(edits.y, ny);
  return x || y ? [...(x ?? [0, nx - 1]), ...(y ?? [0, ny - 1])] : null;
}

// The values kept of an item (null: open at that end)
export function keptValues(edits: Edits, key: string): [number | null, number | null] {
  const own = edits.values[key] ?? NO_VALUE_EDITS;
  const valid = (text: string) => {
    const number = numberOf(text);
    return number === null || Number.isNaN(number) ? null : number;
  };
  return [valid(own.below), valid(own.above)];
}

// Whether any edit is typed or checked (of the items given)
export function hasEdits(edits: Edits, keys: string[]): boolean {
  const typed = [
    ...edits.x,
    ...edits.y,
    ...edits.channels,
    edits.regions,
    edits.pixels,
    edits.ratio,
    edits.pad,
    edits.added,
    edits.seed,
    ...keys.flatMap((key) => Object.values(edits.values[key] ?? NO_VALUE_EDITS)),
  ];
  return typed.some((text) => text.trim() !== '') || edits.minify || edits.noise;
}

// What prep makes the errors of a draft from, if its edits have it make
// them (of a cube or an image without errors): the noise of each channel,
// or the noise added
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

// ---------------------------------------------------------------------------
// What a draft needs

// A draft as the server describes its files: its kind, the slots of the
// items its dataset is of (see usedSlots; none until the library's schema
// is read, see useResolved), the draft, and the arrays of each item (by
// key)
export interface Resolved {
  kind: Kind;
  slots: Slot[];
  draft: Draft;
  arrays: Record<string, Arrays>;
  footprint: Footprint;
  // How the spectral axis of its cube is read (see useResolved)
  reading: Reading;
}

// The problems of a draft, at the paths of the fields that fix them (see
// ProblemsProvider): of an item, under its key ([key, 'data'], [key,
// 'error'], [key, 'error_kind'], [key, 'mask'], and the library's paths
// under [key], e.g. [key, 'spectral', 'unit']); of its footprint,
// ['footprint']; of the edits, ['prepare']; of maps none of which has
// anything, ['files']. The library's keep its
// severity; what the user is still to give is an error. How its files fit
// together is the library's to say (see useDatasetProblems); the name is
// the caller's.
export function problemsOf(resolved: Resolved): Problem[] {
  const problems = [...inputProblems(resolved), ...footprintProblems(resolved)];
  for (const [key, found] of Object.entries(headerProblems(resolved))) {
    for (const problem of found)
      problems.push({
        severity: problem.severity,
        path: [key, ...problem.path],
        message: problem.message,
      });
  }
  const first = firstData(resolved);
  if (first) problems.push(...editProblems(resolved, first));
  return problems;
}

// The path in the page of an option of a dataset (see datasetOptions):
// of a cube or a flux map, under the key of its one item, but the
// footprint, of the dataset
export function pagePath(kind: Kind, path: Problem['path']): Problem['path'] {
  return kind === 'moments' || path.length === 0 || path[0] === 'footprint'
    ? path
    : [KINDS[kind].first[0], ...path];
}

// Whether a draft waits for the header of a file it names
export function isReading({ slots, draft, arrays, footprint }: Resolved): boolean {
  const footprintPending =
    draft.footprint !== undefined &&
    !footprint.error &&
    (!footprint.current ||
      (footprint.found === undefined && !toChoose(draft.footprint, footprint.inFile)));
  return (
    footprintPending ||
    slots.some((slot) => {
      const of = arrays[slot.key] ?? NO_ARRAYS;
      return (
        draft.items[slot.key].files.data !== undefined &&
        !of.errors.data &&
        (of.found.data === undefined || !of.current)
      );
    })
  );
}

// The problems of the footprint of a draft: of its file
function footprintProblems({ draft, footprint }: Resolved): Problem[] {
  if (draft.footprint === undefined) return [];
  if (footprint.error)
    return [error(['footprint'], `'${draft.footprint.file.split('/').pop()}' unreadable`)];
  if (toChoose(draft.footprint, footprint.inFile))
    return [error(['footprint'], 'footprint array not chosen')];
  return planeToChoose(draft.footprint, footprint.found)
    ? [error(['footprint', 'plane'], 'footprint plane not chosen')]
    : [];
}

// The problems the library finds of the data of each item (by its key),
// once every description is of what is given (one read again for a line
// just typed is of the line before)
export function headerProblems(resolved: Resolved): Record<string, ArrayProblem[]> {
  const { slots, arrays } = resolved;
  if (slots.some((slot) => !(arrays[slot.key] ?? NO_ARRAYS).current)) return {};
  return Object.fromEntries(
    slots.map((slot) => [slot.key, arrays[slot.key]?.found.data?.problems ?? []]),
  );
}

// (the data of the first item with data of the number of axes of the kind)
function firstData({ kind, slots, arrays }: Resolved): ArrayInfo | undefined {
  return slots
    .map((slot) => arrays[slot.key]?.found.data)
    .find((data) => data !== undefined && kept(data).length === KINDS[kind].ndim);
}

const error = (path: Problem['path'], message: string): Problem => ({
  severity: 'error',
  path,
  message,
});

// What the user is still to give of the files of a draft
function inputProblems(resolved: Resolved): Problem[] {
  const { kind, slots, draft, arrays } = resolved;
  if (kind === 'moments' && slots.every((slot) => isEmpty(draft.items[slot.key])))
    return [error(['files'], 'no map has data')];
  const problems: Problem[] = [];
  for (const slot of slots) {
    const of = arrays[slot.key] ?? NO_ARRAYS;
    const item = draft.items[slot.key];
    const data = of.found.data;
    const file = item.files.data?.file.split('/').pop();
    if (item.files.data === undefined) problems.push(error([slot.key, 'data'], 'missing'));
    else if (of.errors.data)
      problems.push(error([slot.key, 'data'], `'${file}' unreadable · ${of.errors.data}`));
    else if (data !== undefined) {
      if (planeToChoose(item.files.data, data))
        problems.push(
          error([slot.key, 'data', 'plane'], `plane not chosen · one of ${imagesOf(data).length}`),
        );
      for (const role of ['error', 'mask'] as const) {
        const array = of.found[role];
        const name = role === 'error' ? 'errors' : 'mask';
        if (of.errors[role])
          problems.push(error([slot.key, role], `${name} unreadable · ${of.errors[role]}`));
        else if (toChoose(item.files[role], of.inFile[role]))
          problems.push(error([slot.key, role], `${name} array not chosen`));
        else if (planeToChoose(item.files[role], array))
          problems.push(error([slot.key, role, 'plane'], `${name} plane not chosen`));
        else if (
          role === 'error' &&
          array !== undefined &&
          item.errorValue === null &&
          errorKindOf(item, of) === null
        )
          problems.push(error([slot.key, 'error_kind'], 'error kind missing · σ, σ² or 1/σ²'));
      }
      if (item.errorValue?.trim() === '')
        problems.push(error([slot.key, 'error'], 'value missing'));
      else if (item.errorValue !== null && !(Number(item.errorValue) > 0))
        problems.push(error([slot.key, 'error'], `error '${item.errorValue}' not > 0`));
    }
  }
  return problems;
}

function editProblems({ kind, slots, draft, arrays }: Resolved, data: ArrayInfo): Problem[] {
  const { edits } = draft;
  const keys = slots.map((slot) => slot.key);
  const typed = [
    ...edits.x,
    ...edits.y,
    ...edits.channels,
    edits.regions,
    edits.pixels,
    edits.ratio,
    edits.pad,
    edits.added,
    edits.seed,
    ...keys.flatMap((key) => Object.values(edits.values[key] ?? NO_VALUE_EDITS)),
  ];
  const wrong = typed.find((text) => Number.isNaN(numberOf(text)));
  if (wrong !== undefined) return [error(['prepare'], `'${wrong}' not a number`)];
  const shape = kept(data);
  const ranges = [
    [edits.x, shape[0], 'x'],
    [edits.y, shape[1], 'y'],
    ...(kind === 'cube' ? [[edits.channels, shape[2], 'channels'] as const] : []),
  ] as const;
  for (const [range, size, name] of ranges) {
    const crop = rangeOf(range, size);
    if (crop && !(0 <= crop[0] && crop[0] <= crop[1] && crop[1] < size))
      return [error(['prepare'], `${name} ${crop[0]}–${crop[1]} outside 0–${size - 1}`)];
  }
  if (kind === 'moments' && hasEdits(edits, keys)) {
    const errors = keys.filter(
      (key) => draft.items[key].files.error !== undefined && draft.items[key].errorValue === null,
    );
    const kinds = new Set(
      errors
        .map((key) => errorKindOf(draft.items[key], arrays[key] ?? NO_ARRAYS))
        .filter((k) => k !== null),
    );
    if (kinds.size > 1) return [error(['prepare'], 'error kinds differ · prep needs one')];
  }
  // (sigma clipping leaves out the line emission of a cube with the rest)
  if (kind === 'cube' && keys.some((key) => (edits.values[key]?.sigma ?? '').trim() !== '')) {
    return [
      {
        severity: 'warning',
        path: ['prepare'],
        message: 'outliers σ on a cube · removes line emission',
      },
    ];
  }
  return [];
}

// ---------------------------------------------------------------------------
// The options of a dataset, and of prep

// A file of an item as the options of a dataset name it ({file, hdu}, and
// the plane, of an array of several images; relative to the project), or
// as prep takes it (relative to the workspace: its path, or its path and
// its array if its file has others)
function fileOption(
  item: Item,
  arrays: Arrays,
  role: Role,
  project: string,
): Record<string, unknown> | undefined {
  const chosen = item.files[role];
  const array = arrays.found[role];
  if (chosen === undefined || array === undefined || planeToChoose(chosen, array)) return undefined;
  return {
    file: inProject(chosen.file, project),
    hdu: arrayRef(arrays.inFile[role] ?? [], array),
    ...planeOption(chosen),
  };
}

function planeOption({ plane }: FileArray): { plane?: number } {
  return plane === undefined ? {} : { plane };
}

type PrepFile = string | { file: string; hdu: string | number; plane?: number };

function prepFile(item: Item, arrays: Arrays, role: Role): PrepFile | null {
  const chosen = item.files[role];
  const array = arrays.found[role];
  if (chosen === undefined || array === undefined) return null;
  if (role === 'error' && item.errorValue !== null) return null;
  return arrayFile(chosen, arrays.inFile[role] ?? [], array);
}

// A file as prep takes it: its path, or its path and its array if it has
// others, or several images
function arrayFile(chosen: FileArray, inFile: ArrayInfo[], array: ArrayInfo): PrepFile {
  return inFile.length === 1 && chosen.plane === undefined
    ? chosen.file
    : { file: chosen.file, hdu: arrayRef(inFile, array), ...planeOption(chosen) };
}

// A path of the workspace relative to a project, and back
export function inProject(path: string, project: string): string {
  const prefix = project === '.' ? '' : `${project}/`;
  return path.startsWith(prefix) ? path.slice(prefix.length) : path;
}

function inWorkspace(path: string, project: string): string {
  return project === '.' ? path : `${project}/${path}`;
}

// The options of an item in a dataset (its files, its error value, and
// what its file of errors holds unless standard deviations)
function itemOptions(item: Item, arrays: Arrays, project: string): Record<string, unknown> {
  const options: Record<string, unknown> = {};
  for (const { role } of ROLES) {
    if (role === 'error' && item.errorValue !== null) {
      if (item.errorValue.trim() !== '') options.error = Number(item.errorValue);
    } else {
      const file = fileOption(item, arrays, role, project);
      if (file !== undefined) options[role] = file;
    }
  }
  const errorKind = errorKindOf(item, arrays);
  if (
    item.errorValue === null &&
    options.error !== undefined &&
    errorKind !== null &&
    errorKind !== 'sigma'
  )
    options.error_kind = errorKind;
  const maskKind = maskKindOf(item, arrays);
  if (options.mask !== undefined && maskKind !== 'valid') options.mask_kind = maskKind;
  if (item.unit.trim() !== '') options.unit = item.unit.trim();
  return options;
}

// The option of the footprint of a draft (see fileOption), if it has one
function footprintOption({ draft, footprint }: Resolved, project: string): Record<string, unknown> {
  const { found, inFile } = footprint;
  if (draft.footprint === undefined || found === undefined || planeToChoose(draft.footprint, found))
    return {};
  return {
    footprint: {
      file: inProject(draft.footprint.file, project),
      hdu: arrayRef(inFile, found),
      ...planeOption(draft.footprint),
    },
  };
}

// The options of the dataset of a draft as its files are (no prep)
export function datasetOptions(resolved: Resolved, project: string): Record<string, unknown> {
  const { kind, slots, draft, arrays } = resolved;
  const options: Record<string, unknown> = { type: KINDS[kind].type };
  if (kind === 'moments') {
    for (const slot of slots)
      options[slot.key] = itemOptions(
        draft.items[slot.key],
        arrays[slot.key] ?? NO_ARRAYS,
        project,
      );
    return { ...options, ...footprintOption(resolved, project) };
  }
  const key = KINDS[kind].first[0];
  Object.assign(options, itemOptions(draft.items[key], arrays[key] ?? NO_ARRAYS, project));
  Object.assign(options, footprintOption(resolved, project));
  if (kind === 'cube') {
    const spectral = spectralOptions(draft.spectral, arrays[key]?.found.data);
    if (Object.keys(spectral).length > 0) options.spectral = spectral;
  }
  return options;
}

// The options of an item that a draft holds (see itemOptions), and of
// the spectral axis of a cube (see datasetOptions)
const ITEM_OPTIONS = ['data', 'mask', 'error', 'error_kind', 'mask_kind', 'unit'];
const SPECTRAL_OPTIONS = ['kind', 'convention', 'rest', 'unit', 'medium'];

// Options but those of some keys
function without(options: unknown, keys: string[]): Record<string, unknown> {
  const all =
    options !== null && typeof options === 'object' ? (options as Record<string, unknown>) : {};
  return Object.fromEntries(Object.entries(all).filter(([key]) => !keys.includes(key)));
}

// The options of a dataset saved again from its draft: those of the draft
// and those saved that it does not hold (e.g. a beam, or world coordinates
// given in place of those of a header), but for reference pixels given if
// prep made its files (a crop moves them)
export function savedAgain(
  info: KindInfo,
  saved: Record<string, unknown>,
  options: Record<string, unknown>,
  prepared: boolean,
): Record<string, unknown> {
  const pixels = prepared ? ['rpix'] : [];
  if (info.kind === 'moments') {
    const slots = info.slots.map((slot) => slot.key);
    const merged = { ...options, ...without(saved, ['type', 'footprint', ...slots, ...pixels]) };
    for (const key of slots)
      if (options[key] !== undefined)
        merged[key] = { ...(options[key] as object), ...without(saved[key], ITEM_OPTIONS) };
    return merged;
  }
  const merged = {
    ...options,
    ...without(saved, ['type', 'footprint', 'spectral', ...ITEM_OPTIONS, ...pixels]),
  };
  const spectral = {
    ...(options.spectral as object | undefined),
    ...without(saved.spectral, [...SPECTRAL_OPTIONS, ...pixels]),
  };
  if (Object.keys(spectral).length > 0) merged.spectral = spectral;
  return merged;
}

// Whether the draft needs prep to be a dataset: only its edits do (a cube
// of wavelengths becomes velocities by the rest of its dataset)
export function needsPrep({ slots, draft }: Resolved): boolean {
  return hasEdits(
    draft.edits,
    slots.map((slot) => slot.key),
  );
}

export interface PrepRequest {
  task: PrepTask;
  options: Record<string, unknown>;
}

// The job of prep of a draft (its edits), writing into the folder data of
// the project. The draft has no error (see problemsOf).
export function prepRequest(
  { kind, slots, draft, arrays, footprint }: Resolved,
  project: string,
): PrepRequest {
  const { edits } = draft;
  const first = arrays[slots[0].key]?.found.data;
  const shape = first ? kept(first) : [0, 0, 0];
  const region = cropRegion(edits, shape);
  const roi = region && [region[0], region[1] + 1, region[2], region[3] + 1];
  const common = {
    roi_spat: roi,
    ccl_lcount: integerOf(edits.regions),
    ccl_pcount: integerOf(edits.pixels),
    ccl_lratio: numberOf(edits.ratio),
    minify: edits.minify,
    nanpad: integerOf(edits.pad),
    dtype: 'float32',
    output_dir: inWorkspace('data', project),
    file_f:
      draft.footprint && footprint.found
        ? arrayFile(draft.footprint, footprint.inFile, footprint.found)
        : null,
  };
  const files = (key: string) => {
    const item = draft.items[key];
    const of = arrays[key] ?? NO_ARRAYS;
    return {
      file_d: prepFile(item, of, 'data'),
      file_e: prepFile(item, of, 'error'),
      file_m: prepFile(item, of, 'mask'),
      kind: errorKindOf(item, of) ?? undefined,
      maskKind: maskKindOf(item, of),
      unit: item.unit.trim() || null,
    };
  };
  const values = (key: string) => {
    const [below, above] = keptValues(edits, key);
    return {
      clip_min: below,
      clip_max: above,
      sclip_sigma: numberOf(edits.values[key]?.sigma ?? ''),
    };
  };
  if (kind === 'moments') {
    const maps = slots.map((slot) => ({ ...files(slot.key), ...values(slot.key) }));
    const list = <T>(of: (map: (typeof maps)[number]) => T | null) => {
      const items = maps.map(of);
      return items.some((item) => item !== null) ? items : null;
    };
    return {
      task: KINDS.moments.task,
      options: {
        ...common,
        file_d: maps.map((map) => map.file_d),
        file_e: list((map) => map.file_e),
        file_m: list((map) => map.file_m),
        error_kind: maps.find((map) => map.file_e !== null)?.kind ?? 'sigma',
        mask_kind: maps.find((map) => map.file_m !== null)?.maskKind ?? 'valid',
        unit: list((map) => map.unit),
        clip_min: list((map) => map.clip_min),
        clip_max: list((map) => map.clip_max),
        sclip_sigma: list((map) => map.sclip_sigma),
      },
    };
  }
  const key = slots[0].key;
  const own = files(key);
  const base = {
    ...common,
    ...values(key),
    file_d: own.file_d,
    file_m: own.file_m,
    mask_kind: own.maskKind,
    unit: own.unit,
  };
  // (noise added to data without errors, e.g. a simulation without noise)
  const added = own.file_e === null ? numberOf(edits.added) : null;
  const adding = added !== null ? { add_noise: added, seed: integerOf(edits.seed) } : {};
  if (kind === 'image') {
    return {
      task: KINDS.image.task,
      options: {
        ...base,
        file_e: own.file_e,
        error_kind: own.file_e === null ? 'sigma' : own.kind,
        ...adding,
      },
    };
  }
  const channels = rangeOf(edits.channels, shape[2]);
  const noise = edits.noise && own.file_e === null && added === null;
  return {
    task: KINDS.cube.task,
    options: {
      ...base,
      file_e: own.file_e,
      error_kind: own.file_e === null ? 'sigma' : own.kind,
      roi_spec: channels && [channels[0], channels[1] + 1],
      spectral: spectralOptions(draft.spectral, first),
      noise_error: noise,
      ...adding,
    },
  };
}

// The files that a job of prep wrote, by the options of their files (of
// moment maps, a list of each, one for each map)
export type Prepared = Record<string, string | (string | null)[]>;

// The options of a dataset of the files that prep wrote: their errors are
// standard deviations (or the one value of the item stays); a prepared
// cube has velocities in its header
export function preparedOptions(
  { kind, slots, draft }: Resolved,
  prepared: Prepared,
  project: string,
): Record<string, unknown> {
  const options: Record<string, unknown> = { type: KINDS[kind].type };
  slots.forEach((slot, i) => {
    const of = (key: string) => {
      const value = prepared[key];
      return (Array.isArray(value) ? value[i] : value) ?? null;
    };
    const item: Record<string, unknown> = { data: inProject(of('file_d')!, project) };
    const error = of('file_e');
    if (error !== null) item.error = inProject(error, project);
    else if (draft.items[slot.key].errorValue !== null)
      item.error = Number(draft.items[slot.key].errorValue);
    const mask = of('file_m');
    if (mask !== null) item.mask = inProject(mask, project);
    if (kind === 'moments') options[slot.key] = item;
    else Object.assign(options, item);
  });
  if (typeof prepared.file_f === 'string') options.footprint = inProject(prepared.file_f, project);
  return options;
}

// ---------------------------------------------------------------------------
// From a dataset of the project, and from the record of its preparation

// A file option of a dataset or of prep: a path, or {file, hdu, plane}
function fileArrayOf(value: unknown, base: (path: string) => string): FileArray | undefined {
  if (typeof value === 'string') return { file: base(value), array: 0 };
  if (value !== null && typeof value === 'object') {
    const { file, hdu = 0, plane } = value as { file?: unknown; hdu?: unknown; plane?: unknown };
    if (typeof file === 'string' && (typeof hdu === 'string' || typeof hdu === 'number'))
      return { file: base(file), array: hdu, ...(typeof plane === 'number' ? { plane } : {}) };
  }
  return undefined;
}

function errorKindOption(value: unknown): ErrorKind | null {
  return ERROR_KINDS.find(({ kind }) => kind === value)?.kind ?? null;
}

function maskKindOption(value: unknown): MaskKind {
  return MASK_KINDS.find(({ kind }) => kind === value)?.kind ?? 'valid';
}

// The item of the options of an item of a dataset (paths relative to the
// project)
function itemOfOptions(options: Record<string, unknown>, project: string): Item {
  const base = (path: string) => inWorkspace(path, project);
  const files: Item['files'] = {};
  for (const { role } of ROLES) {
    const file = fileArrayOf(options[role], base);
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

// The draft of a dataset of the project as it is (its files, no edits)
export function draftOfDataset(
  info: KindInfo,
  options: Record<string, unknown>,
  project: string,
): Draft {
  const items: Record<string, Item> = {};
  if (info.kind === 'moments') {
    for (const slot of info.slots) {
      const item = options[slot.key];
      if (item !== null && typeof item === 'object')
        items[slot.key] = itemOfOptions(item as Record<string, unknown>, project);
    }
  } else items[info.first[0]] = itemOfOptions(options, project);
  return {
    items,
    spectral: spectralOfOptions(options.spectral),
    edits: NO_EDITS,
    footprint: fileArrayOf(options.footprint, (path) => inWorkspace(path, project)),
  };
}

// How the files of a dataset were prepared (see the server's
// PreparationInfo): paths relative to the workspace
export interface Preparation {
  task: string;
  options: Record<string, unknown>;
  files: Prepared;
  time: string;
}

// The prepared data file of each item of a dataset (paths of the
// workspace), by key
export function dataFiles(
  info: KindInfo,
  options: Record<string, unknown>,
  project: string,
): Record<string, string> {
  const draft = draftOfDataset(info, options, project);
  return Object.fromEntries(
    Object.entries(draft.items).flatMap(([key, item]) =>
      item.files.data ? [[key, item.files.data.file]] : [],
    ),
  );
}

// The draft of a dataset of prepared files, from the record of their
// preparation: the original files, and the edits that made them. The
// dataset gives the items (of moment maps, which map each file is).
export function draftOfPreparation(
  info: KindInfo,
  dataset: Record<string, unknown>,
  record: Preparation,
  project: string,
): Draft {
  const { options } = record;
  const files = dataFiles(info, dataset, project);
  const prepared = record.files.file_d;
  // (the index of each item in the lists of prep)
  const index = (key: string) => (Array.isArray(prepared) ? prepared.indexOf(files[key]) : 0);
  const at = (value: unknown, i: number) =>
    Array.isArray(value) && info.kind === 'moments' ? value[i] : value;
  const base = (path: string) => path;
  const saved = draftOfDataset(info, dataset, project);
  const items: Record<string, Item> = {};
  const values: Record<string, ValueEdits> = {};
  for (const key of Object.keys(files)) {
    const i = index(key);
    if (i < 0) continue;
    // (the unit of the values: as prep was given it, or else as the dataset
    // states it)
    const unit = at(options.unit, i);
    const item: Item = {
      files: {},
      errorValue: null,
      errorKind: errorKindOption(options.error_kind),
      maskKind: maskKindOption(options.mask_kind),
      unit: typeof unit === 'string' ? unit : (saved.items[key]?.unit ?? ''),
    };
    for (const [role, option] of [
      ['data', 'file_d'],
      ['error', 'file_e'],
      ['mask', 'file_m'],
    ] as const) {
      const file = fileArrayOf(at(options[option], i), base);
      if (file !== undefined) item.files[role] = file;
    }
    const error = saved.items[key]?.errorValue ?? null;
    if (item.files.error === undefined && error !== null) item.errorValue = error;
    items[key] = item;
    const text = (value: unknown) => (typeof value === 'number' ? String(value) : '');
    values[key] = {
      below: text(at(options.clip_min, i)),
      above: text(at(options.clip_max, i)),
      sigma: text(at(options.sclip_sigma, i)),
    };
  }
  const range = (value: unknown, from: number): Range =>
    Array.isArray(value) && typeof value[from] === 'number' && typeof value[from + 1] === 'number'
      ? [String(value[from]), String(value[from + 1] - 1)]
      : ['', ''];
  const text = (value: unknown) => (typeof value === 'number' ? String(value) : '');
  return {
    items,
    spectral: spectralOfOptions(options.spectral),
    footprint: fileArrayOf(options.file_f, base),
    edits: {
      x: range(options.roi_spat, 0),
      y: range(options.roi_spat, 2),
      channels: range(options.roi_spec, 0),
      values,
      regions: text(options.ccl_lcount),
      pixels: text(options.ccl_pcount),
      ratio: text(options.ccl_lratio),
      minify: options.minify === true,
      pad: text(options.nanpad),
      noise: options.noise_error === true,
      added: text(options.add_noise),
      seed: text(options.seed),
    },
  };
}

// The edits of a draft in words, one line each (for the record of how a
// dataset was made)
export function editsInWords(info: KindInfo, draft: Draft, kinds: AxisChoice[]): string[] {
  const { edits } = draft;
  const lines: string[] = [];
  const range = (r: Range) => `${r[0] || '0'}–${r[1] || 'end'}`;
  const crops = [
    edits.x.some(Boolean) && `x ${range(edits.x)}`,
    edits.y.some(Boolean) && `y ${range(edits.y)}`,
    edits.channels.some(Boolean) && `channels ${range(edits.channels)}`,
  ].filter(Boolean);
  if (crops.length) lines.push(`Cropped to ${crops.join(', ')}`);
  if (edits.noise) lines.push('Errors from the noise of each channel');
  if (edits.added.trim())
    lines.push(
      `Added Gaussian noise of ${edits.added.trim()}${edits.seed.trim() ? ` (seed ${edits.seed.trim()})` : ''}, its errors`,
    );
  for (const slot of presentSlots(info, draft)) {
    const own = edits.values[slot.key] ?? NO_VALUE_EDITS;
    const of = info.kind === 'moments' ? ` of ${slotName(slot).toLowerCase()}` : '';
    if (own.below || own.above)
      lines.push(`Kept the values${of} from ${own.below || '−∞'} to ${own.above || '∞'}`);
    if (own.sigma) lines.push(`Left out the values${of} beyond ${own.sigma}σ`);
  }
  const regions = [
    edits.regions && `the ${edits.regions} largest`,
    edits.pixels && `of ${edits.pixels} pixels or more`,
    edits.ratio && `of ${edits.ratio}× the largest or more`,
  ].filter(Boolean);
  if (regions.length) lines.push(`Kept the regions ${regions.join(', ')}`);
  if (edits.minify) lines.push('Cropped to the pixels left');
  if (edits.pad) lines.push(`Padded by ${edits.pad} pixels`);
  const rest = restOf(draft.spectral);
  if (rest) lines.push(`Velocities of the line at ${rest}`);
  if (draft.spectral.convention) lines.push(`Velocities read as ${draft.spectral.convention}`);
  const said = kinds.find(({ value }) => value === draft.spectral.kind);
  if (said) lines.push(`Spectral axis read as ${said.title.toLowerCase()}`);
  if (draft.spectral.axisUnit) lines.push(`Spectral axis read in ${draft.spectral.axisUnit}`);
  if (draft.spectral.medium)
    lines.push(`Optical velocities of wavelengths in ${draft.spectral.medium}`);
  return lines;
}

// The draft of the files that prep wrote for a draft resolved (of its
// items, in their order): their headers state velocities, and they have
// no edits
export function draftOfPrepared({ slots, draft }: Resolved, prepared: Prepared): Draft {
  const items: Record<string, Item> = {};
  slots.forEach((slot, i) => {
    const of = (key: string) => {
      const value = prepared[key];
      return (Array.isArray(value) ? value[i] : value) ?? null;
    };
    const files: Item['files'] = {};
    for (const [role, key] of [
      ['data', 'file_d'],
      ['error', 'file_e'],
      ['mask', 'file_m'],
    ] as const) {
      const file = of(key);
      if (file !== null) files[role] = { file, array: 0 };
    }
    const own = draft.items[slot.key];
    items[slot.key] = {
      files,
      errorValue: files.error ? null : own.errorValue,
      errorKind: 'sigma',
      maskKind: 'valid',
      unit: '',
    };
  });
  const footprint =
    typeof prepared.file_f === 'string' ? { file: prepared.file_f, array: 0 } : undefined;
  return { items, spectral: NO_SPECTRAL, edits: NO_EDITS, footprint };
}

// A name for a dataset of a file (e.g. NGC2403 of NGC2403.cube.fits), not
// one of those taken
export function suggestName(file: string, taken: string[]): string {
  const stem = (file.split('/').pop() ?? '')
    .replace(/\.(fits|fit|fts)(\.gz)?$/i, '')
    .replace(/^prep_/, '')
    .replace(/[^A-Za-z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '');
  const base = stem || 'dataset';
  if (!taken.includes(base)) return base;
  for (let n = 2; ; n++) if (!taken.includes(`${base}_${n}`)) return `${base}_${n}`;
}
