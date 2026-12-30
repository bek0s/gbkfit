// The model of an observation of the Studio, without React: its options
// (those of the library: see gbkfit.observation), in the sections of its
// sheet (its kind, what its kind alone has, its sampling, its instrument,
// its light and noise), and what each is in a few words. An
// observation stands alone, on a sampling of its own: the data it is
// fitted to are paired with it by the fits.
import { startOfMember } from '@/entities/library/newItems';
import {
  firstSentence,
  memberOf,
  membersOf,
  propertiesOf,
  resolve,
  typeOf,
  type Defs,
  type Schema,
} from '@/entities/library/schema';
import type { PsfWidth } from '@/shared/api/contract';
import { isObject, withKey, type Options } from '@/shared/lib/options';

// The options of an observation by the section of the sheet that sets them
// (which section shows an option; every rule of them is the library's):
// what it sees; its instrument and the noise of its mock data; how its
// model is matched to the data a fit pairs it with; and how accurately
// and fast it is made. The others of its kind (e.g. its pixels, its
// channels, its regions, its UV coverage) are its sampling.
const SEES_KEYS = ['tracer'];
export const MATCHING_KEYS = [
  'unit',
  'offsets',
  'flux_scale',
  'pixel_weights',
  'smooth_weights',
  'median_size',
  'name',
];
export const ACCURACY_KEYS = [
  'oversampling',
  'subpixels',
  'depth',
  'source_grid',
  'dtype',
  'fft_dtype',
];
const GROUPED = new Set([
  'type',
  'instrument',
  'noise',
  ...SEES_KEYS,
  ...MATCHING_KEYS,
  ...ACCURACY_KEYS,
]);

// The options of the sampling that a kind of observation alone has (e.g.
// the slit of a long slit), in sections of their own, by title
export const OWN_SECTIONS: { id: string; title: string; keys: string[] }[] = [
  { id: 'moments', title: 'Moments', keys: ['orders', 'method', 'flux_floor'] },
  { id: 'regions', title: 'Regions', keys: ['regions'] },
  { id: 'slit', title: 'Slit', keys: ['slit_pa', 'slit_width', 'sky_rval'] },
  {
    id: 'grism',
    title: 'Grism',
    keys: ['trace', 'slit_mask', 'exposures', 'sky_sampling', 'resampled'],
  },
  { id: 'interferometer', title: 'Interferometer', keys: ['fov', 'coverage', 'transform', 'eps'] },
  {
    id: 'profiles',
    title: 'Profiles',
    keys: ['functions', 'radii', 'assumed_distance', 'inclination'],
  },
];

// The options of the sampling that place it on the sky (its reference
// pixel and position there, its rotation), shown as asked
export const PLACE_KEYS = ['rpix', 'rval', 'rota'];

// The options of a spectral axis always shown (its channels: how many, how
// wide, where, and the convention of their velocities); the others as
// asked
export const CHANNEL_KEYS = ['size', 'step', 'rval', 'convention'];

// The kinds of observations, in the order of the library: each its type,
// title and what it is in a line (the first clause of its description)
export function kindsOf(defs: Defs | undefined): { type: string; title: string; line: string }[] {
  if (!defs) return [];
  const seen = new Set<string>();
  return membersOf(defs.observation ?? {}, defs).flatMap((m) => {
    const type = typeOf(m);
    if (type === undefined || seen.has(type)) return [];
    seen.add(type);
    return [
      { type, title: typeof m.title === 'string' ? m.title : type, line: kindLine(m.description) },
    ];
  });
}

// What a kind is in a line: the first clause of its description (to its
// first colon), else its first sentence
export function kindLine(description: unknown): string {
  if (typeof description !== 'string') return '';
  return firstSentence(description).split(':')[0].trim();
}

// The options of the sampling of a kind (see the module; also those in
// sections of their own), in the order of its schema
export function samplingKeys(member: Schema | undefined): string[] {
  return member ? Object.keys(propertiesOf(member)).filter((key) => !GROUPED.has(key)) : [];
}

// An observation given the sampling of a dataset (see the server's
// /observations/of-dataset): each option the data give, in place of its
// own, or removed if they give it only in a fit (null: e.g. their
// regions); its others stay (e.g. the channels of the cube that maps are
// measured from)
export function withSampling(options: Options, sampling: Options): Options {
  return Object.entries(sampling).reduce(
    (next, [key, value]) => withKey(next, key, value ?? undefined),
    options,
  );
}

// An observation like a dataset (what the data give one of their kind: see
// the server's /observations/of-dataset): of their kind, on their
// sampling, seen with their beam, if they have one; what else it has stays,
// as its kind takes it
export function likeDataset(
  options: Options,
  given: { type: string; sampling: Options; psf: Options | null },
  defs: Defs | undefined,
): Options {
  const next = withSampling(
    options.type === given.type ? options : unsampledAs(options, given.type, defs),
    given.sampling,
  );
  return given.psf
    ? { ...next, instrument: { ...objectAt(next, 'instrument'), psf: given.psf } }
    : next;
}

// An observation given another kind, its sampling that which the kind
// starts with. The channels of the cube that maps are measured from are
// not given a number: they then cover the velocities of the data of a fit
function unsampledAs(options: Options, type: string, defs: Defs | undefined): Options {
  const to = memberOf(defs, 'observation', type);
  const { spectral, ...start } = startOfMember(to);
  const kept = retypedObservation(
    options,
    memberOf(defs, 'observation', options.type),
    to,
    type,
    defs,
  );
  const others = Object.entries(kept).filter(([key]) => !samplingKeys(to).includes(key));
  return {
    type,
    ...start,
    ...(isObject(spectral) && { spectral: withKey(spectral, 'size', undefined) }),
    ...Object.fromEntries(others),
  };
}

// Whether a kind has an option (by its schema)
export function hasOption(member: Schema | undefined, key: string): boolean {
  return member !== undefined && key in propertiesOf(member);
}

// The forms an option of a member takes (but null), resolved: those of a
// choice (anyOf), or the one
function formsOfOption(member: Schema | undefined, key: string, defs: Defs | undefined): Schema[] {
  const node = member && defs ? propertiesOf(member)[key] : undefined;
  if (!node || !defs) return [];
  const forms = Array.isArray(node.anyOf) ? (node.anyOf as Schema[]) : [node];
  return forms.map((form) => resolve(form, defs)).filter((form) => form.type !== 'null');
}

// The parts of the instrument of a kind (e.g. an image: its primary beam
// and its PSF): the options of the instrument it takes, as the library
// declares them
export function instrumentParts(member: Schema | undefined, defs: Defs | undefined): string[] {
  const form = formsOfOption(member, 'instrument', defs).find((f) => f.properties);
  return form ? Object.keys(propertiesOf(form)) : [];
}

// The types of a family that an option of a member takes (e.g. the
// tracers of a kind): those of the members it names, in order; null if it
// takes the whole family
export function familyTypesOf(
  member: Schema | undefined,
  key: string,
  defs: Defs | undefined,
): string[] | null {
  const forms = formsOfOption(member, key, defs);
  const types = forms.map(typeOf).filter((t): t is string => typeof t === 'string');
  return types.length > 0 && types.length === forms.length ? types : null;
}

// An observation given another kind (the member of each, from and to):
// the options it has that the new kind takes alike are kept (see keptValue);
// of those it has otherwise, or that its kind does not have, the new kind
// has what it starts with (e.g. a slit one number of pixels, for the two of
// an image); the others are dropped (e.g. for an image, the LSF of a cube)
export function retypedObservation(
  options: Options,
  from: Schema | undefined,
  to: Schema | undefined,
  type: string,
  defs: Defs | undefined,
): Options {
  const before = from ? propertiesOf(from) : {};
  const after = to ? propertiesOf(to) : {};
  const kept: Options = {};
  for (const [key, value] of Object.entries(options)) {
    if (key === 'type' || !(key in after) || !(key in before) || !defs) continue;
    const next = keptValue(value, before[key], after[key], defs);
    if (next !== undefined) kept[key] = next;
  }
  const begun = Object.entries(startOfMember(to)).filter(
    ([key]) => key in options || !(key in before),
  );
  return { type, ...Object.fromEntries(begun), ...kept };
}

// A value of an option (of the schema node from) as one of the schema
// node to takes it (undefined if it takes none of it): the value, if
// the two are alike (but their words, see shape) or the option to takes
// its type (e.g. a tracer of lines); of an object, its options that the
// object of to takes alike (e.g. the parts of an instrument)
function keptValue(value: unknown, from: Schema, to: Schema, defs: Defs): unknown {
  if (JSON.stringify(shape(from, defs)) === JSON.stringify(shape(to, defs))) return value;
  if (!isObject(value)) return undefined;
  if (typeof value.type === 'string') return takesType(to, value.type, defs) ? value : undefined;
  const source = objectForm(from, defs);
  const target = objectForm(to, defs);
  if (!source || !target) return undefined;
  const before = propertiesOf(source);
  const after = propertiesOf(target);
  const kept: Options = {};
  for (const [key, item] of Object.entries(value)) {
    if (!(key in before) || !(key in after)) continue;
    const next = keptValue(item, before[key], after[key], defs);
    if (next !== undefined) kept[key] = next;
  }
  return Object.keys(kept).length > 0 ? kept : undefined;
}

// What a schema node takes, without its words (titles, descriptions,
// examples, defaults), its references resolved
function shape(node: unknown, defs: Defs, depth = 0): unknown {
  if (Array.isArray(node)) return node.map((item) => shape(item, defs, depth));
  if (!isObject(node) || depth > 12) return node;
  const resolved = typeof node.$ref === 'string' ? resolve(node, defs) : node;
  return Object.fromEntries(
    Object.entries(resolved)
      .filter(([key]) => !['title', 'description', 'examples', 'default'].includes(key))
      .map(([key, item]) => [key, shape(item, defs, depth + 1)]),
  );
}

// The forms of a schema node (but null), resolved
function formsOfNode(node: Schema, defs: Defs): Schema[] {
  const forms = Array.isArray(node.anyOf) ? (node.anyOf as Schema[]) : [node];
  return forms.map((form) => resolve(form, defs)).filter((form) => form.type !== 'null');
}

// Whether a schema node takes a value of a type of a family: one of its
// forms is of the type, or is a family with a member of it
function takesType(node: Schema, type: string, defs: Defs): boolean {
  return formsOfNode(node, defs).some(
    (form) => typeOf(form) === type || membersOf(form, defs).some((m) => typeOf(m) === type),
  );
}

// The form of a schema node that is an object of options, if any
function objectForm(node: Schema, defs: Defs): Schema | undefined {
  return formsOfNode(node, defs).find((form) => form.properties && typeOf(form) === undefined);
}

// The number of the options of keys that are given
export function givenCount(options: Options, keys: string[]): number {
  return keys.filter((key) => options[key] != null).length;
}

// The noise of mock data of its options in a few words: its kind, its
// level and how it is correlated (e.g. 'Gaussian 0.01 · as the PSF')
export function noiseOf(
  options: Options,
  titleOf: (family: string, type: unknown) => string,
): string {
  const kind = titleOf('noise', options.type);
  const level =
    typeof options.rms === 'number'
      ? ` ${options.rms}`
      : options.error != null
        ? ' of an error map'
        : '';
  const spatial = options.spatial_correlation;
  const correlated =
    spatial === 'instrument' ? ' · as the PSF' : spatial != null ? ' · correlated on the sky' : '';
  return `${kind}${level}${correlated}`;
}

// The two numbers of an option of a pair given as one or two (e.g. the
// size of an observation: 64 or [64, 48]; 1 for one not given)
export function pairOf(value: unknown): [number, number] {
  const [a, b] = Array.isArray(value) ? value : [value, value];
  return [Number(a) || 1, Number(b ?? a) || 1];
}

// An option of an observation as an object (none: an empty one)
export function objectAt(options: Options, key: string): Options {
  const value = options[key];
  return isObject(value) ? value : {};
}

// The text of an option (none if not given, or not text)
export function textAt(options: Options, key: string): string | null {
  const value = options[key];
  return typeof value === 'string' ? value : null;
}

// An option set or removed at a path of options (an object made on the
// way, one left empty removed)
export function withPath(options: Options, path: string[], value: unknown): Options {
  if (path.length === 1) return withKey(options, path[0], value);
  const inner = withPath(objectAt(options, path[0]), path.slice(1), value);
  return withKey(options, path[0], Object.keys(inner).length ? inner : undefined);
}

// The ellipse of a PSF or a beam at half its maximum: the FWHM of its
// major and minor axes (arcsec), and the position angle of its major axis
// (degrees, east of north)
export interface Ellipse {
  major: number;
  minor: number;
  angle: number;
}

export const ellipseOf = (width: PsfWidth): Ellipse => ({
  major: width.fwhm_major,
  minor: width.fwhm_minor,
  angle: width.position_angle ?? 0,
});
