// The pixels of a map and the shown part of them. The marks over the map read these from a context
// (see Marks).
import { createContext, useContext } from 'react';

// A pixel, with y up. The numbers can also be fractions, for a place between pixels.
export type Pixel = [x: number, y: number];

// A box of pixels, with the last pixel included
export type Region = [x0: number, x1: number, y0: number, y1: number];

export interface MapPixels {
  shape: [ny: number, nx: number];
  // The shown part of the map. It can reach beyond the map. For a field on the sky it can start and
  // end within a pixel.
  shown: Region;
  // The selected box, or the box that is being drawn. The map outside the box is dimmed.
  selection: Region | null;
}

export const MapPixelsContext = createContext<MapPixels | null>(null);

export function useMapPixels(): MapPixels {
  const pixels = useContext(MapPixelsContext);
  if (pixels === null) throw new Error('a mark of a map is not over a map');
  return pixels;
}

// The width and the height of a box in pixels
export const sizeOf = ([x0, x1, y0, y1]: Region): [across: number, up: number] => [
  x1 - x0 + 1,
  y1 - y0 + 1,
];
