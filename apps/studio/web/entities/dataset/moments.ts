// The moments of the spectra of a cube, with the names that the library gives them. The server
// computes maps of the moments of a cube, and the maps can also be the items of a dataset.
import type { MomentName } from '@/shared/api/contract';
import { unitText } from '@/shared/lib/units';
import type { Colours } from '@/shared/map/range';

export interface Moment {
  key: MomentName;
  title: string;
  about: string;
  colours: Exclude<Colours, number>;
  method: 'moments' | 'gauss_hermite';
}

export const MOMENTS: Moment[] = [
  {
    key: 'moment0',
    title: 'Intensity',
    about:
      'Moment 0: the values summed over the channels, times their width. Of values per beam (e.g. Jy/beam), a surface brightness integrated over velocity; of values per pixel, a flux',
    colours: 'sequential',
    method: 'moments',
  },
  {
    key: 'moment1',
    title: 'Velocity',
    about: 'Moment 1: the mean velocity of each spectrum',
    colours: 'median',
    method: 'moments',
  },
  {
    key: 'moment2',
    title: 'Dispersion',
    about: 'Moment 2: the dispersion of the velocities of each spectrum',
    colours: 'sequential',
    method: 'moments',
  },
  {
    key: 'skewness',
    title: 'Skewness',
    about: 'Moment 3 over the dispersion cubed: the asymmetry of each spectrum',
    colours: 'zero',
    method: 'moments',
  },
  {
    key: 'excess_kurtosis',
    title: 'Kurtosis',
    about:
      'Moment 4 over the dispersion to the 4th, less 3 (0 for a Gaussian): the tails of each spectrum',
    colours: 'zero',
    method: 'moments',
  },
  {
    key: 'h3',
    title: 'h3',
    about: 'Of a Gauss-Hermite series fitted to each spectrum: its asymmetry (0 for a Gaussian)',
    colours: 'zero',
    method: 'gauss_hermite',
  },
  {
    key: 'h4',
    title: 'h4',
    about:
      'Of a Gauss-Hermite series fitted to each spectrum: peaked (above 0) or flat-topped (below 0)',
    colours: 'zero',
    method: 'gauss_hermite',
  },
];

// The first three moments describe every spectrum. The others describe its shape.
export const FIRST_MOMENTS = MOMENTS.slice(0, 3);
export const SHAPE_MOMENTS = MOMENTS.slice(3);

// The moment of an item in a dataset of moment maps, if it is one of the first three
export function momentOfItem(item: string): Moment | undefined {
  return FIRST_MOMENTS.find(({ key }) => key === item);
}

// The title of an item of an observation. `brightness` is the word for the brightness where the
// title is shown.
export function titleOfItem(item: string, brightness: string): string {
  if (item === 'brightness') return brightness;
  return momentOfItem(item)?.title ?? item.replace(/^moment(\d)$/, 'Moment $1');
}

// The colour scale of an item. For velocities it is centred on the systemic velocity of the model,
// if this is known.
export function coloursOfItem(item: string, systemic: number | null = null): Colours {
  if (item === 'moment1' && systemic !== null) return systemic;
  const isShape = /^moment[3-9]$/.test(item);
  return MOMENTS.find(({ key }) => key === item)?.colours ?? (isShape ? 'zero' : 'sequential');
}

// The unit of the map of a moment, from the unit of the cube
export function unitOfMoment(key: MomentName, unit: string | null): string {
  if (key === 'moment0') return unit ? `${unitText(unit)} km/s` : 'km/s';
  return key === 'moment1' || key === 'moment2' ? 'km/s' : '';
}

// The default signal-to-noise ratio that a voxel needs to count for the moments (see seed_snr in
// the views of the server)
export const MOMENTS_SNR = 5;

// The line whose moments are shown: the chosen line, or the first one if the cube does not have the
// chosen line; null if the cube has fewer than two known lines, because the moments then use all
// channels
export function lineShown(lines: string[], chosen: string | null): string | null {
  if (lines.length < 2) return null;
  return chosen !== null && lines.includes(chosen) ? chosen : lines[0];
}
