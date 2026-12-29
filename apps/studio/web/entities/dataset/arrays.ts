// The arrays of a file (e.g. the HDUs of a FITS file, see DataArray) as
// GBKFIT reads them: without their axes of length 1, by name or by index
import type { DataArray, FileAxis } from '@/shared/api/contract';
import type { Beam } from '@/shared/map/SkyMarks';

// The pixels of an array along x and y, and the channels of a cube, as GBKFIT
// reads it: without its axes of length 1
export function kept(array: DataArray): number[] {
  return array.shape.filter((size) => size > 1).toReversed();
}

// Its axes, in the same order
export function keptAxes(array: DataArray): FileAxis[] {
  return array.axes.filter((_, i) => array.shape[i] > 1).toReversed();
}

// The rest of the velocities of an array as an option gives it, to the 7
// digits that are shown of it (e.g. '6562.8 Angstrom'; null: not known)
export function restIn(array: DataArray): string | null {
  const rest = array.spectral?.rest;
  return rest ? `${Number(rest.value.toPrecision(7))} ${rest.unit}` : null;
}

// How a configuration names an array: by its name if no other array of
// its file has it, or else by its index
export function arrayRef(arrays: DataArray[], array: DataArray): string | number {
  return array.name && arrays.filter((a) => a.name === array.name).length === 1
    ? array.name
    : array.index;
}

export function arrayLabel(array: DataArray): string {
  return array.name || `array ${array.index}`;
}

// What an array has of the beam of its data: one, or one of each channel
export type ArrayBeam = Pick<DataArray, 'beam' | 'channel_beams'>;

// The beam to draw on a map of an array: at a channel, if it has one of each
// (none, if it has none, or one of each and the map is of several)
export function beamAt(array: ArrayBeam | null, channel: number | null): Beam | null {
  const beam = array?.beam ?? (channel === null ? null : array?.channel_beams[channel]);
  return beam?.bmaj && beam.bmin ? { major: beam.bmaj, minor: beam.bmin, angle: beam.bpa } : null;
}

// The images of an array of several that is described as one of them (see
// the server's DataArray.planes: e.g. the maps of the lines of MaNGA), by
// name, or else by number (from 0, e.g. 'plane 3'); none of an array of
// one
export function imagesOf(array: DataArray | undefined): string[] {
  return array !== undefined && array.shape.length === 2
    ? array.planes.map((name, i) => name || `plane ${i}`)
    : [];
}

// Whether two arrays are of the same images (e.g. the velocities of some
// lines and their errors)
export function sameImages(a: DataArray | undefined, b: DataArray | undefined): boolean {
  const images = imagesOf(a);
  return images.length > 0 && images.join() === imagesOf(b).join();
}

// Whether two arrays have the same axes: their pixels, and what their headers say of them
export function sameAxes(a: DataArray, b: DataArray): boolean {
  const axesOf = ({ shape, axes }: DataArray) => JSON.stringify([shape, axes]);
  const [p, q] = [a.header_range ?? [], b.header_range ?? []];
  const areNear =
    p.length === q.length && p.every((x, i) => Math.abs(x - q[i]) <= 1e-6 * Math.abs(x));
  return axesOf(a) === axesOf(b) && areNear;
}
