// The colours of the light in the 3d view, on the scale and with the colour map of the other views
import { colourAt, isOfTheme, type ColourChoice, type Rgb } from '@/shared/design/ramp';
import type { Scale } from '@/shared/map/scale';
import { lightOn } from '../light';

const LEVELS = 1024;

// Light that is fainter than this on its scale (from 0 to 1) fades into the background
const FADE = 0.1;

/**
 * The background of the light. The colour map of the theme begins near the background of the page.
 * Another map can begin at the opposite end, e.g. at black on a white page. On the page it would
 * then draw a ring around the galaxy, so it has its own beginning as the background.
 */
export const backgroundOf = (choice: ColourChoice, stops: Rgb[], page: Rgb): Rgb =>
  isOfTheme(choice) ? page : stops[0];

/**
 * A row of opaque pixels for light from 0 to the peak. The steps are even in the fourth root of the
 * light, because the logarithmic scale shows light that is very faint.
 */
export function lightColours(
  scale: Scale,
  stops: Rgb[],
  background: Rgb,
): Uint8ClampedArray<ArrayBuffer> {
  const { on, range } = lightOn(scale, 1);
  const pixels = new Uint8ClampedArray(4 * LEVELS);
  for (let i = 0; i < LEVELS; i++) {
    const light = on((i / (LEVELS - 1)) ** 4);
    const at = i === 0 ? 0 : (light - range[0]) / (range[1] - range[0]);
    const left = 1 - smooth(at / FADE);
    const colour = colourAt(stops, at).map((c, k) => c + left * (background[k] - stops[0][k]));
    pixels.set([...colour, 255], 4 * i);
  }
  return pixels;
}

// Rises smoothly from 0 to 1, as smoothstep does in a shader
function smooth(at: number): number {
  const t = Math.min(1, Math.max(0, at));
  return t * t * (3 - 2 * t);
}
