// The sections of the sheet of an observation, and the options in each.
import { propertiesOf, type Schema } from '@/entities/library/schema';

// Which section of the sheet has which options. There are sections for what the observation sees,
// for its instrument and the noise of its mock data, for how its model is matched to the data in a
// fit, for the accuracy and speed of the model, and for its sampling. This is only about the order
// on the screen. The rules for the options come from the library.
export const MATCHING_KEYS = [
  'unit',
  'offsets',
  'flux_scale',
  'background',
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
// Sampling options that only some types of observation have, e.g. the slit of a long slit. They
// have sections of their own.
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

// The options that place the sampling on the sky: the reference pixel, its position, and the
// rotation. They are only shown when the user asks for them.
export const PLACE_KEYS = ['rpix', 'rval', 'rota'];

// The options of a spectral axis that are always shown: the number, the width and the position of
// the channels, and the convention of the velocities. The others are only shown when the user asks
// for them.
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

// The sampling options of a type, in the order of its schema, including those in sections of their
// own
export const samplingKeys = (member: Schema | undefined): string[] =>
  Object.keys(propertiesOf(member)).filter((key) => SAMPLING.has(key));

// The options of a type that no section has, e.g. a new option of the library
export const otherKeys = (member: Schema | undefined): string[] =>
  Object.keys(propertiesOf(member)).filter((key) => !GROUPED.has(key));
