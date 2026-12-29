// The ink of the marks over a picture, e.g. its scale bar: the text of the page on a halo
// of its ground, or the other way about over a picture that is near the text itself, as a
// colour map that starts at black is by day (--ink and --ink-halo, see base.css).
import type { Scheme } from '@/shared/design/palette';
import { rgb, type Rgb } from '@/shared/design/ramp';

// A picture is judged by so many pixels across, those of its corners, where its marks are,
// so many pixels wide
const SIDE = 16;
const CORNER = 4;

let sampler: CanvasRenderingContext2D | null = null;

// Marks the canvas of a picture just painted with the ink of what is over it, which is
// what follows it in its place
export function setInk(canvas: HTMLCanvasElement, { fg, bg }: Scheme): void {
  sampler ??= newSampler();
  if (!sampler || canvas.width === 0 || canvas.height === 0) return;
  // The page shows where the picture is clear
  sampler.fillStyle = bg;
  sampler.fillRect(0, 0, SIDE, SIDE);
  sampler.drawImage(canvas, 0, 0, SIDE, SIDE);
  const { data } = sampler.getImageData(0, 0, SIDE, SIDE);
  const isAtEnd = (at: number) => at < CORNER || at >= SIDE - CORNER;
  const corners = Array.from({ length: SIDE ** 2 }, (_, k) => k)
    .filter((k) => isAtEnd(k % SIDE) && isAtEnd(Math.floor(k / SIDE)))
    .map((k) => lightness([data[4 * k], data[4 * k + 1], data[4 * k + 2]]));
  const ground = corners.reduce((sum, each) => sum + each, 0) / corners.length;
  const awayFrom = (colour: string) => Math.abs(ground - lightness(rgb(colour)));
  // Over one in between, the halo is enough: the ink does not turn with every channel
  canvas.dataset.ink = 2 * awayFrom(fg) < awayFrom(bg) ? 'turned' : 'plain';
}

function newSampler(): CanvasRenderingContext2D | null {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = SIDE;
  return canvas.getContext('2d', { willReadFrequently: true });
}

// As the eye weighs the colours, 0 to 255
const lightness = ([r, g, b]: Rgb): number => 0.299 * r + 0.587 * g + 0.114 * b;
