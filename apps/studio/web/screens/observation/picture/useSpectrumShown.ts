import { pixelsOf } from '@/entities/evaluation/items';
import { useView, type Evaluated } from '@/entities/evaluation/queries';
import type { SlitSpectra } from '@/entities/observation/slit';
import { regionOr, type InRegions } from '@/entities/observation/regions';
import { readable } from '@/shared/lib/format';
import { useLast } from '@/shared/lib/useLast';
import type { Pixel } from '@/shared/map/pixels';
import type { ObservedMap } from './useObservedMap';
import { spectrumAt, type Spectra } from './useObservedSpectra';

export interface SpectrumShown {
  values: (number | null)[];
  // The velocities of the channels (km/s)
  velocities: number[];
  // The text for the place of the spectrum, e.g. 'of pixel 3, 4'
  of: string | null;
  // The pixel of the spectrum; null if the observation is not a cube
  pixel: Pixel | null;
}

// The spectrum of the picked pixel, position along a slit, or region. If none is picked, the middle
// one is used. The last spectrum stays until the next one is read.
export function useSpectrumShown({
  observed,
  pixel,
  cube,
  kind,
  spectra,
  alongSlit,
  inRegions,
}: {
  observed: Evaluated | undefined;
  // The clicked pixel. For a slit, x is the index of the position.
  pixel: Pixel | null;
  cube: ObservedMap['cube'];
  kind: ObservedMap['kind'];
  spectra: Spectra | undefined;
  // The spectra of a slit; null if the observation has no slit
  alongSlit: SlitSpectra | undefined | null;
  inRegions: InRegions | null;
}): {
  spectrum: SpectrumShown | undefined;
  // The pixel of the cube that the spectrum is of; null without a cube
  at: Pixel | null;
  // The index of the position along the slit, or of the region
  place: number | null;
} {
  const at = cube ? pixelOr(pixel, pixelsOf(cube)) : null;
  const read = useView((at && observed) ?? null, {
    view: 'spectra',
    item: cube?.name ?? null,
    kinds: [kind],
    region: { kind: 'pixel', x: at?.[0] ?? 0, y: at?.[1] ?? 0 },
  }).data;
  const ofPixel = read?.of[kind];
  const place =
    alongSlit !== null
      ? placeOr(pixel?.[0], alongSlit?.positions.length ?? 0)
      : inRegions && regionOr(pixel, inRegions);
  const spectrumNow = (): SpectrumShown | undefined => {
    if (cube)
      return ofPixel && read.answer.spectral_axis
        ? {
            values: ofPixel.values,
            velocities: read.answer.spectral_axis.values,
            of: at && `of pixel ${at[0]}, ${at[1]}`,
            pixel: at,
          }
        : undefined;
    if (!spectra || place === null) return undefined;
    return {
      values: spectrumAt(spectra, place),
      velocities: spectra.velocities,
      of:
        alongSlit === null
          ? `of region ${place + 1}`
          : alongSlit
            ? `at ${readable(alongSlit.positions[place], 3)}″ along the slit`
            : null,
      pixel: null,
    };
  };
  return { spectrum: useLast(spectrumNow()), at, place };
}

const middleOf = (n: number) => Math.floor((n - 1) / 2);

// The picked pixel, or the middle pixel if the cube does not have the picked one
const pixelOr = (pixel: Pixel | null, [nx, ny]: number[]): Pixel =>
  pixel && pixel[0] < nx && pixel[1] < ny ? pixel : [middleOf(nx), middleOf(ny)];

// The picked index, or the middle one of n if there is no such index; null if n is 0
const placeOr = (place: number | undefined, n: number): number | null =>
  n === 0 ? null : place !== undefined && place < n ? place : middleOf(n);
