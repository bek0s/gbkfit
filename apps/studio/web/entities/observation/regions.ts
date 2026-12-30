// The regions of an observation of data in regions, e.g. fibres, apertures or bins, for its picture
// (see ObservationPicture): the region of each pixel, the values of the regions as a map, and their
// outlines.
import type { SkyFrame } from '@/shared/lib/sky';

// The region of a pixel that lies in no region
export const NOWHERE = -1;

// The regions as a map of the field. `region` has the region of each pixel, counted from 0, or
// NOWHERE. x is the fastest axis. `pixels` is the size of the map, and `count` is the number of
// regions.
export interface RegionMap {
  region: ArrayLike<number>;
  pixels: [nx: number, ny: number];
  count: number;
}

// A map of the regions whose pixels are `finer` times smaller than those of the observation
export interface InRegions extends RegionMap {
  finer: number;
}

// The region of the picked pixel. If no region is picked, it is the one in the middle of the field,
// or else the first.
export function regionOr(pixel: [number, number] | null, inRegions: InRegions): number {
  const [nx, ny] = inRegions.pixels;
  const picked = pixel ? regionAt(pixel, inRegions) : -1;
  return picked >= 0
    ? picked
    : Math.max(regionAt([Math.floor((nx - 1) / 2), Math.floor((ny - 1) / 2)], inRegions), 0);
}

// The region of a pixel of the map
function regionAt([x, y]: [number, number], { region, pixels: [nx, ny] }: InRegions): number {
  return x < nx && y < ny ? region[y * nx + x] : NOWHERE;
}

// The name of the region of a pixel; null if the pixel lies in no region
export function regionName(pixel: [number, number], inRegions: InRegions): string | null {
  const region = regionAt(pixel, inRegions);
  return region < 0 ? null : `Region ${region + 1}`;
}

// The outlines of all regions, or of one (see outlineOf)
export function regionLines(
  { region, pixels, finer }: InRegions,
  one: number | null,
  at: (corner: [number, number]) => [number, number],
): string {
  return outlineOf(region, pixels[0], one, at, finer > 1);
}

type RegionMaps = Record<'intensity' | 'velocity' | 'dispersion', Float32Array>;

// The intensity, the mean velocity and the dispersion of each region, from its spectrum. `spectra`
// has a row of regions for each channel, and `velocities` are those of the channels (km/s). With
// `floors` only the channels above the floor of the region count.
export function momentsOfRegions(
  spectra: Float32Array,
  velocities: number[],
  floors: Float32Array | null,
): RegionMaps {
  const nregions = spectra.length / velocities.length;
  const width = velocities.length > 1 ? Math.abs(velocities[1] - velocities[0]) : 1;
  const of = () => new Float32Array(nregions).fill(NaN);
  const maps: RegionMaps = { intensity: of(), velocity: of(), dispersion: of() };
  for (let r = 0; r < nregions; r++) {
    let [light, first, second] = [0, 0, 0];
    velocities.forEach((v, c) => {
      const value = spectra[c * nregions + r];
      if (!Number.isFinite(value) || (floors && value < floors[r])) return;
      light += value;
      first += value * v;
      second += value * v * v;
    });
    maps.intensity[r] = light * width;
    if (light <= 0) continue;
    const mean = first / light;
    maps.velocity[r] = mean;
    maps.dispersion[r] = Math.sqrt(Math.max(0, second / light - mean * mean));
  }
  return maps;
}

// The dispersion of the noise of each region, from the difference between its spectra with and
// without noise
export function noiseOfRegions(
  noisy: Float32Array,
  model: Float32Array,
  nregions: number,
): Float32Array {
  const nchannels = model.length / nregions;
  return Float32Array.from({ length: nregions }, (_, r) => {
    let sum = 0;
    for (let c = 0; c < nchannels; c++)
      sum += (noisy[c * nregions + r] - model[c * nregions + r]) ** 2;
    return Math.sqrt(sum / nchannels);
  });
}

// The values of the regions as a map. A pixel in no region is NaN.
export function onPixels(values: Float32Array, region: ArrayLike<number>): Float32Array {
  return Float32Array.from(region, (one) => (one < 0 ? NaN : (values[one] ?? NaN)));
}

// The outlines of the regions of a map that is nx pixels wide, or of one region, as an SVG path.
// `at` gives the place of a corner of a pixel in the picture. With `isRound` the outline goes from
// the middle of one side to the middle of the next, for regions such as fibres that do not consist
// of whole pixels.
export function outlineOf(
  region: ArrayLike<number>,
  nx: number,
  one: number | null,
  at: (corner: [number, number]) => [number, number],
  isRound = false,
): string {
  const ny = region.length / nx;
  const regionAt = (x: number, y: number) =>
    x < 0 || y < 0 || x >= nx || y >= ny ? NOWHERE : region[y * nx + x];
  const isApart = (a: number, b: number) => a !== b && (one === null || a === one || b === one);
  const lines: string[] = [];
  const draw = (...ends: [number, number][]) =>
    lines.push(
      `M${ends
        .map((end) =>
          at(end)
            .map((v) => +v.toPrecision(6))
            .join(' '),
        )
        .join('L')}`,
    );
  for (let y = 0; y <= ny; y++) {
    for (let x = 0; x <= nx; x++) {
      // The four pixels around the corner, and the middles of the sides between them where two
      // regions meet
      const [lowerLeft, lowerRight, upperLeft, upperRight] = [
        regionAt(x - 1, y - 1),
        regionAt(x, y - 1),
        regionAt(x - 1, y),
        regionAt(x, y),
      ];
      const sides: [number, number][] = [];
      if (isApart(lowerLeft, upperLeft)) sides.push([x - 0.5, y]);
      if (isApart(lowerRight, upperRight)) sides.push([x + 0.5, y]);
      if (isApart(lowerLeft, lowerRight)) sides.push([x, y - 0.5]);
      if (isApart(upperLeft, upperRight)) sides.push([x, y + 0.5]);
      if (isRound && sides.length === 2) draw(sides[0], sides[1]);
      else sides.forEach((side) => draw(side, [x, y]));
    }
  }
  return lines.join('');
}

// Gives the place of a corner of a pixel in the picture of a field: the distance from its centre,
// along its pixels (arcsec; see SkyPlane)
export function placeInPicture(
  [nx, ny]: number[],
  { step }: SkyFrame,
): (corner: [number, number]) => [number, number] {
  return ([x, y]) => [(x - nx / 2) * Math.abs(step[0]), (y - ny / 2) * Math.abs(step[1])];
}

// The frame of a map whose pixels are `finer` times smaller
export function finerFrame({ step, rpix, rota }: SkyFrame, finer: number): SkyFrame {
  const at = (pixel: number) => (pixel + 0.5) * finer - 0.5;
  return { step: [step[0] / finer, step[1] / finer], rpix: [at(rpix[0]), at(rpix[1])], rota };
}
