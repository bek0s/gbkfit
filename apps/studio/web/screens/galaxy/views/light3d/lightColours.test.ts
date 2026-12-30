import { expect, test } from 'vitest';
import type { Rgb } from '@/shared/design/ramp';
import { backgroundOf, lightColours } from './lightColours';

const GREY: Rgb[] = [
  [0, 0, 0],
  [255, 255, 255],
];
const WHITE: Rgb = [255, 255, 255];

// The red of the colour of a light, relative to the peak
const at = (pixels: Uint8ClampedArray, light: number) =>
  pixels[4 * Math.round(light ** 0.25 * (pixels.length / 4 - 1))];

test('the light has the colours of the maps, on each scale', () => {
  for (const [scale, light, shown] of [
    ['linear', 0.5, 0.5],
    ['sqrt', 0.25, 0.5],
    ['log', 0.01, 0.5],
    ['log', 1, 1],
  ] as const)
    expect(at(lightColours(scale, GREY, GREY[0]), light) / 255).toBeCloseTo(shown, 1);
});

test('faint light fades into the background, without a step', () => {
  const pixels = lightColours('log', GREY, WHITE);
  expect(at(pixels, 0)).toBe(255);
  const reds = Array.from({ length: pixels.length / 4 }, (_, i) => pixels[4 * i]);
  const steps = reds.slice(1).map((red, i) => Math.abs(red - reds[i]));
  expect(Math.max(...steps)).toBeLessThan(16);
  // Light that is not faint has its own colour
  expect(at(pixels, 0.01)).toBe(at(lightColours('log', GREY, GREY[0]), 0.01));
});

test('only the colour map of the theme has the background of the page', () => {
  expect(backgroundOf({ map: 'studio', inverted: false }, GREY, WHITE)).toBe(WHITE);
  expect(backgroundOf({ map: 'studio', inverted: true }, GREY, WHITE)).toBe(GREY[0]);
  expect(backgroundOf({ map: 'grey', inverted: false }, GREY, WHITE)).toBe(GREY[0]);
});
