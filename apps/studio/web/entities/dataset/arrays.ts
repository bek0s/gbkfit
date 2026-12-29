// The arrays of a file (e.g. the HDUs of a FITS file, see ArrayInfo) as
// GBKFIT reads them: without their axes of length 1, by name or by index
import type { ArrayInfo } from '@/shared/api/contract';
import type { Beam } from '@/shared/map/SkyMarks';

// The shape of an array without its axes of length 1, as GBKFIT reads it
export function kept(array: ArrayInfo): number[] {
  return array.shape.filter((size) => size > 1);
}

export function keptAxes(array: ArrayInfo): string[] {
  return array.axes.filter((_, i) => array.shape[i] > 1);
}

export function keptAxisUnits(array: ArrayInfo): string[] {
  return array.axis_units.filter((_, i) => array.shape[i] > 1);
}

// How a configuration names an array: by its name if no other array of
// its file has it, or else by its index
export function arrayRef(arrays: ArrayInfo[], array: ArrayInfo): string | number {
  return array.name && arrays.filter((a) => a.name === array.name).length === 1
    ? array.name
    : array.index;
}

export function arrayLabel(array: ArrayInfo): string {
  return array.name || `array ${array.index}`;
}

// The beam of an array to draw on its map: at a channel, if it has one of
// each (none, if it has none, or one of each and the map is of several)
export function beamAt(beam: ArrayInfo['beam'] | undefined, channel: number | null): Beam | null {
  if (!beam) return null;
  const [major, minor, angle] = [beam.bmaj, beam.bmin, beam.bpa].map((axis) =>
    Array.isArray(axis) ? (channel === null ? undefined : axis[channel]) : axis,
  );
  return major && minor && angle !== undefined ? { major, minor, angle } : null;
}

// The images of an array of several that is described as one of them (see
// the server's ArrayInfo.planes: e.g. the maps of the lines of MaNGA), by
// name, or else by number (from 0, e.g. 'plane 3'); none of an array of
// one
export function imagesOf(array: ArrayInfo | undefined): string[] {
  return array !== undefined && array.shape.length === 2
    ? array.planes.map((name, i) => name || `plane ${i}`)
    : [];
}

// Whether two arrays are of the same images (e.g. the velocities of some
// lines and their errors)
export function sameImages(a: ArrayInfo | undefined, b: ArrayInfo | undefined): boolean {
  const images = imagesOf(a);
  return images.length > 0 && images.join() === imagesOf(b).join();
}
