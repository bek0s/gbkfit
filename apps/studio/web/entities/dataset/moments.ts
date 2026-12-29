// The moments of the spectra of a cube: as the server measures their maps, to
// look at the cube, and as the items of a dataset of moment maps.
import { unitText } from '@/shared/lib/units';
import type { Colours } from '@/shared/map/range';

export type MomentKey = 'flux' | 'velocity' | 'dispersion' | 'skewness' | 'kurtosis' | 'h3' | 'h4';

export interface Moment {
  key: MomentKey;
  // The item of a dataset of moment maps that is the same
  item?: string;
  title: string;
  about: string;
  colours: Exclude<Colours, number>;
  method: 'moments' | 'gauss_hermite';
}

export const MOMENTS: Moment[] = [
  {
    key: 'flux',
    item: 'moment0',
    title: 'Intensity',
    about:
      'Moment 0: the values summed over the channels, times their width. Of values per beam (e.g. Jy/beam), a surface brightness integrated over velocity; of values per pixel, a flux',
    colours: 'sequential',
    method: 'moments',
  },
  {
    key: 'velocity',
    item: 'moment1',
    title: 'Velocity',
    about: 'Moment 1: the mean velocity of each spectrum',
    colours: 'median',
    method: 'moments',
  },
  {
    key: 'dispersion',
    item: 'moment2',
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
    key: 'kurtosis',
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

// The first three, which describe any spectrum; the others tell its shape
export const FIRST_MOMENTS = MOMENTS.slice(0, 3);
export const SHAPE_MOMENTS = MOMENTS.slice(3);

// The moment that an item of a dataset of moment maps is, of the first three
export function momentOfItem(item: string): Moment | undefined {
  return MOMENTS.find((moment) => moment.item === item);
}

// The unit of a map of a moment, by that of the values of the cube
export function unitOfMoment(key: MomentKey, unit: string | null): string {
  if (key === 'flux') return unit ? `${unitText(unit)} km/s` : 'km/s';
  return key === 'velocity' || key === 'dispersion' ? 'km/s' : '';
}

// The signal-to-noise ratio from which the moments of data are measured, at
// first (see the views of the server)
export const MOMENTS_SNR = 5;

// The line of a cube that its moments are about: that chosen, if it is one of
// them, or else the first (null: a cube of one line, or of lines not known,
// whose moments are of all its channels)
export function lineShown(lines: string[], chosen: string | null): string | null {
  if (lines.length < 2) return null;
  return chosen !== null && lines.includes(chosen) ? chosen : lines[0];
}
