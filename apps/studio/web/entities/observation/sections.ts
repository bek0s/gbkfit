// The sections of the sheet of an observation, by the options that each sets.
import { propertiesOf, type Schema } from '@/entities/library/schema';

// The options of an observation by the section of the sheet that sets them
// (which section shows an option; every rule of them is the library's):
// what it sees; its instrument and the noise of its mock data; how its
// model is matched to the data a fit pairs it with; how accurately and
// fast it is made; and its sampling (e.g. its pixels, its channels, its
// regions, its UV coverage).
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

const SAMPLING = new Set([
  'size',
  'step',
  'spectral',
  ...PLACE_KEYS,
  ...OWN_SECTIONS.flatMap(({ keys }) => keys),
]);
const GROUPED = new Set([
  'type',
  'instrument',
  'noise',
  'tracer',
  ...MATCHING_KEYS,
  ...ACCURACY_KEYS,
  ...SAMPLING,
]);

// The options of the sampling of a kind, also those in sections of their
// own, in the order of its schema
export const samplingKeys = (member: Schema | undefined): string[] =>
  Object.keys(propertiesOf(member)).filter((key) => SAMPLING.has(key));

// Those of a kind that no section has, e.g. one that the library took since
export const otherKeys = (member: Schema | undefined): string[] =>
  Object.keys(propertiesOf(member)).filter((key) => !GROUPED.has(key));
