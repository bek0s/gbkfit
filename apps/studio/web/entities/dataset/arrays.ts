// The arrays of a file, e.g. the HDUs of a FITS file (see the server's DataArray). GBKFIT ignores
// axes of length 1, and names an array by its name or its index.
import type { DataArray, FileAxis } from '@/shared/api/contract';
import type { Beam } from '@/shared/lib/sky';

// The number of pixels of an array along x and y, and, for a cube, the number of channels. Axes of
// length 1 are left out.
export function kept(array: DataArray): number[] {
  return array.shape.filter((size) => size > 1).toReversed();
}

// The axes of an array, in the same order
export function keptAxes(array: DataArray): FileAxis[] {
  return array.axes.filter((_, i) => array.shape[i] > 1).toReversed();
}

// The rest wavelength or frequency of an array, in the form of an option, e.g. '6562.8 Angstrom',
// with 7 digits; null if it is not known
export function restIn(array: DataArray): string | null {
  const rest = array.spectral?.rest;
  return rest ? `${Number(rest.value.toPrecision(7))} ${rest.unit}` : null;
}

// The reference to an array in a configuration: its name, or its index if another array of the file
// has the same name
export function arrayRef(arrays: DataArray[], array: DataArray): string | number {
  return array.name && arrays.filter((a) => a.name === array.name).length === 1
    ? array.name
    : array.index;
}

export function arrayLabel(array: DataArray): string {
  return array.name || `array ${array.index}`;
}

// The beam of an array: one for all channels, or one for each
export type ArrayBeam = Pick<DataArray, 'beam' | 'channel_beams'>;

// The beam to draw on a map of an array; null if there is none. If each channel has its own beam,
// it is the beam of the given channel, and there is none for a map of several channels.
export function beamAt(array: ArrayBeam | null, channel: number | null): Beam | null {
  const beam = array?.beam ?? (channel === null ? null : array?.channel_beams[channel]);
  return beam?.bmaj && beam.bmin ? { major: beam.bmaj, minor: beam.bmin, angle: beam.bpa } : null;
}

// The names of the images of an array that has several, e.g. the maps of the lines in files of
// MaNGA (see the server's DataArray.planes). An image without a name is called by its number from
// 0, e.g. 'plane 3'. The list is empty if the array has only one image.
export function imagesOf(array: DataArray | undefined): string[] {
  return array !== undefined && array.shape.length === 2
    ? array.planes.map((name, i) => name || `plane ${i}`)
    : [];
}

// Whether two arrays have the same images, e.g. the velocities of some lines and their errors
export function sameImages(a: DataArray | undefined, b: DataArray | undefined): boolean {
  const images = imagesOf(a);
  return images.length > 0 && images.join() === imagesOf(b).join();
}

// Whether two arrays have the same number of pixels and the same axes in their headers
export function sameAxes(a: DataArray, b: DataArray): boolean {
  const axesOf = ({ shape, axes }: DataArray) => JSON.stringify([shape, axes]);
  const [p, q] = [a.header_range ?? [], b.header_range ?? []];
  const areNear =
    p.length === q.length && p.every((x, i) => Math.abs(x - q[i]) <= 1e-6 * Math.abs(x));
  return axesOf(a) === axesOf(b) && areNear;
}
