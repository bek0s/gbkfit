// The pixels of a map, and those of it that are shown, for what is drawn over
// it (see Marks).
import { createContext, useContext } from 'react';

// A pixel (y up), or a place between pixels
export type Pixel = [x: number, y: number];

// A box of pixels, inclusive
export type Region = [x0: number, x1: number, y0: number, y1: number];

export interface MapPixels {
  shape: [ny: number, nx: number];
  // It can reach beyond the map, and of a field on the sky start and end within a pixel
  shown: Region;
  // The box selected, or being drawn, out of which the map is dimmed
  selection: Region | null;
}

export const MapPixelsContext = createContext<MapPixels | null>(null);

export function useMapPixels(): MapPixels {
  const pixels = useContext(MapPixelsContext);
  if (pixels === null) throw new Error('a mark of a map is not over a map');
  return pixels;
}

// The pixels across and up a box
export const sizeOf = ([x0, x1, y0, y1]: Region): [across: number, up: number] => [
  x1 - x0 + 1,
  y1 - y0 + 1,
];
