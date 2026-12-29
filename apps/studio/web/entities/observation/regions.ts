// The regions of an observation of data in regions (fibres, apertures or
// bins), as its picture shows them (see ObservationPicture): the region
// of each pixel of a map of its field (as the server's
// /observations/sampling says it: 0-based, -1 in none; x fastest), what
// each region sees, on its pixels, and the lines about them.
import type { ObservationSampling } from '@/shared/api/queries';
import type { SkyFrame } from '@/shared/lib/sky';

// The region of each pixel of a map of the field of an observation, the
// pixels of this map, how many times finer they are than those of the
// observation, and how many regions it has
export interface InRegions {
  region: number[];
  pixels: number[];
  finer: number;
  count: number;
}

export function inRegionsOf(sampling: ObservationSampling | undefined): InRegions | undefined {
  const { regions, field, nregions } = sampling ?? {};
  return regions && field && nregions
    ? { ...regions, finer: regions.pixels[0] / field.pixels[0], count: nregions }
    : undefined;
}

// The region of the pixel picked, or by default that in the middle of the
// field, or the first
export function regionOr(pixel: [number, number] | null, inRegions: InRegions): number {
  const [nx, ny] = inRegions.pixels;
  const picked = pixel ? regionAt(pixel, inRegions) : -1;
  return picked >= 0
    ? picked
    : Math.max(regionAt([Math.floor((nx - 1) / 2), Math.floor((ny - 1) / 2)], inRegions), 0);
}

// The region of a pixel of their map (-1: in none), and its name
function regionAt([x, y]: [number, number], { region, pixels: [nx, ny] }: InRegions): number {
  return x < nx && y < ny ? region[y * nx + x] : -1;
}

export function regionName(pixel: [number, number], inRegions: InRegions): string | null {
  const region = regionAt(pixel, inRegions);
  return region < 0 ? null : `Region ${region + 1}`;
}

// The lines about them, or about one (see outlineOf)
export function linesOf(
  { region, pixels, finer }: InRegions,
  one: number | null,
  at: (corner: [number, number]) => [number, number],
): string {
  return outlineOf(region, pixels[0], one, at, finer > 1);
}

type RegionMaps = Record<'intensity' | 'velocity' | 'dispersion', Float32Array>;

// The light of the spectra of regions (a row of them for each channel),
// its mean velocity and its dispersion, over channels of velocities (km/s):
// of each region, of its channels above its floor (none: all of them)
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

// The dispersion of the noise of each region: of its spectrum with noise
// about that without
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

// A value of each region, on the pixels of their map (NaN in none)
export function onPixels(values: Float32Array, region: number[]): Float32Array {
  return Float32Array.from(region, (one) => (one < 0 ? NaN : (values[one] ?? NaN)));
}

// The lines about the regions of a map nx pixels across, or about one of
// them, as an SVG path: each corner of a pixel (0 to nx, 0 to ny) where a
// picture has it (at); of regions that are not of whole pixels (isRound:
// e.g. fibres), from the middle of a side to the middle of the next
export function outlineOf(
  region: number[],
  nx: number,
  one: number | null,
  at: (corner: [number, number]) => [number, number],
  isRound = false,
): string {
  const ny = region.length / nx;
  const regionAt = (x: number, y: number) =>
    x < 0 || y < 0 || x >= nx || y >= ny ? -1 : region[y * nx + x];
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
      // (the pixels about a corner, and the sides between them that meet at
      // it, each to its middle)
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

// Where a corner of a pixel of a field of so many pixels is, on its picture
// (from its centre, along its pixels; arcsec; see SkyPlane)
export function placeInPicture(
  [nx, ny]: number[],
  { step }: SkyFrame,
): (corner: [number, number]) => [number, number] {
  return ([x, y]) => [(x - nx / 2) * Math.abs(step[0]), (y - ny / 2) * Math.abs(step[1])];
}

// The frame of pixels so many times finer
export function finerFrame({ step, rpix, rota }: SkyFrame, finer: number): SkyFrame {
  const at = (pixel: number) => (pixel + 0.5) * finer - 0.5;
  return { step: [step[0] / finer, step[1] / finer], rpix: [at(rpix[0]), at(rpix[1])], rota };
}
