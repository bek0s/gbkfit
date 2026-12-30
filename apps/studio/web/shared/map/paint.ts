// Paints the values of a map as colours. Each value becomes one pixel of the canvas.
import type { Ramp } from '@/shared/design/ramp';
import type { Region } from './pixels';
import { stretched, type Stretch } from './stretch';

export interface Raster {
  // ny rows of nx values, the first row at the bottom, as on the sky
  values: ArrayLike<number>;
  nx: number;
  ny: number;
}

interface PaintOptions {
  ramp: Ramp;
  range: [low: number, high: number];
  stretch?: Stretch;
  // The colour of a pixel that has no value or is not shown; clear by default
  ground?: number;
  isShown?: (value: number, index: number) => boolean;
  // The box of pixels that is painted, by default the whole map. Pixels of the box that lie outside
  // the map stay clear.
  window?: Region;
}

const CLEAR = 0;

// Paint a map on a canvas. The colour of a pixel is looked up in a table of the ramp and not
// computed. This is fast enough to step through the channels of a cube.
export function paintRaster(
  canvas: HTMLCanvasElement,
  { values, nx, ny }: Raster,
  { ramp, range: [low, high], stretch, ground = CLEAR, isShown, window }: PaintOptions,
): void {
  const [x0, x1, y0, y1] = window ?? [0, nx - 1, 0, ny - 1];
  const width = x1 - x0 + 1;
  const height = y1 - y0 + 1;
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d');
  if (!context || width <= 0 || height <= 0) return;
  const image = context.createImageData(width, height);
  const pixels = new Uint32Array(image.data.buffer);
  const { table } = ramp;
  const last = table.length - 1;
  const span = high - low || 1;
  for (let y = Math.max(0, y0); y <= Math.min(ny - 1, y1); y++) {
    const row = (y1 - y) * width - x0;
    for (let x = Math.max(0, x0); x <= Math.min(nx - 1, x1); x++) {
      const index = y * nx + x;
      const value = values[index];
      if (!Number.isFinite(value) || (isShown && !isShown(value, index))) {
        pixels[row + x] = ground;
        continue;
      }
      const fraction = (value - low) / span;
      const at = stretch ? stretched(fraction, stretch) : fraction;
      pixels[row + x] = table[at <= 0 ? 0 : at >= 1 ? last : Math.round(at * last)];
    }
  }
  context.putImageData(image, 0, 0);
}
