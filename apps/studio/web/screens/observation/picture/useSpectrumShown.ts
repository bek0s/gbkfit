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
  // Of its channels, km/s
  velocities: number[];
  // What it is of, in words
  of: string | null;
  // The pixel it is of, of a cube
  pixel: Pixel | null;
}

// The spectrum of the pixel of a cube, of the position along a slit or of the region
// that is picked, or, until one is, of the middle one: the last that was read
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
  // What was clicked: along a slit, its position is x
  pixel: Pixel | null;
  cube: ObservedMap['cube'];
  kind: ObservedMap['kind'];
  spectra: Spectra | undefined;
  // Of an observation along a slit, its spectra; null: it is not
  alongSlit: SlitSpectra | undefined | null;
  inRegions: InRegions | null;
}): {
  spectrum: SpectrumShown | undefined;
  // The pixel of the cube
  at: Pixel | null;
  // The position along the slit, or the region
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

// The pixel picked, or the middle one of a cube without it
const pixelOr = (pixel: Pixel | null, [nx, ny]: number[]): Pixel =>
  pixel && pixel[0] < nx && pixel[1] < ny ? pixel : [middleOf(nx), middleOf(ny)];

// The same of a place among n; null: there is none
const placeOr = (place: number | undefined, n: number): number | null =>
  n === 0 ? null : place !== undefined && place < n ? place : middleOf(n);
