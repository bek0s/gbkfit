// The colours of the marks over a picture, e.g. of the scale bar. Normally a mark has the colour of
// the page's text, with a halo in the colour of the page's background. Over a picture whose own
// colour is close to the text, the two are swapped. That happens by day with a colour map that
// starts at black. The colours are --ink and --ink-halo in base.css.
import type { Scheme } from '@/shared/design/palette';
import { rgb, type Rgb } from '@/shared/design/ramp';

// The picture is judged from a small copy of it, SIDE pixels wide. Only the corners of the copy
// count, CORNER pixels wide each, because the marks are drawn in the corners.
const SIDE = 16;
const CORNER = 4;

let sampler: CanvasRenderingContext2D | null = null;

// Choose the colours of the marks after a picture has been painted on the canvas. The choice is
// written on the canvas, and the style sheet applies it to the elements after the canvas.
export function setInk(canvas: HTMLCanvasElement, { fg, bg }: Scheme): void {
  sampler ??= newSampler();
  if (!sampler || canvas.width === 0 || canvas.height === 0) return;
  // The page can be seen through the clear parts of the picture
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
  // The colours are only swapped if the picture is much closer to the text than to the background.
  // Otherwise the halo is enough, and the marks do not change their colours from one channel to the
  // next.
  canvas.dataset.ink = 2 * awayFrom(fg) < awayFrom(bg) ? 'turned' : 'plain';
}

function newSampler(): CanvasRenderingContext2D | null {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = SIDE;
  return canvas.getContext('2d', { willReadFrequently: true });
}

// The brightness of a colour as the eye sees it, from 0 to 255
const lightness = ([r, g, b]: Rgb): number => 0.299 * r + 0.587 * g + 0.114 * b;
