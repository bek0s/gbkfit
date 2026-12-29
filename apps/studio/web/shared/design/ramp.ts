// The ramps of the maps: sequential, from low to high, or diverging about
// the middle. The sequential one is that of the theme, or another colour
// map, and can be inverted, as the user chose it; the diverging one is
// always that of the theme, as its middle means a value, e.g. 0.
import { useMemo } from 'react';
import { preference, setPreference, usePreference } from '@/shared/api/preferences';
import { colourMaps, STEPS, type Scheme } from './palette';
import { useTokens } from './tokens';

// A colour as its red, green and blue, 0 to 255
export type Rgb = [number, number, number];

export interface Ramp {
  // Its colours at even steps, from low to high
  stops: Rgb[];
  // The same at LEVELS steps, each as the four bytes of a pixel of a canvas
  table: Uint32Array;
}

// More steps than a screen can tell apart
const LEVELS = 1024;

// A colour of the palette, #rrggbb
export function rgb(hex: string): Rgb {
  const channel = (i: number) => parseInt(hex.slice(i, i + 2), 16);
  return [channel(1), channel(3), channel(5)];
}

// A colour as the four bytes of a pixel of a canvas: red, green, blue, alpha
export const packed = ([r, g, b]: Rgb): number => ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0;

export const cssColour = (colour: Rgb): string => `rgb(${colour.join(', ')})`;

// Colours at even steps as a CSS gradient, to the right
export const gradientOf = (colours: Rgb[]): string =>
  `linear-gradient(to right, ${colours.map(cssColour).join(', ')})`;

// The colour at a fraction of a ramp, 0 to 1
export function colourAt(stops: Rgb[], fraction: number): Rgb {
  const t = Math.min(1, Math.max(0, fraction)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(t));
  const mixed = (k: number) => Math.round(stops[i][k] + (stops[i + 1][k] - stops[i][k]) * (t - i));
  return [mixed(0), mixed(1), mixed(2)];
}

// The colours of a ramp at even steps, each as the bytes of a pixel
export function tableOf(stops: Rgb[], levels: number): Uint32Array {
  return Uint32Array.from({ length: levels }, (_, k) => packed(colourAt(stops, k / (levels - 1))));
}

const rampOf = (stops: Rgb[]): Ramp => ({ stops, table: tableOf(stops, LEVELS) });

// The colour maps of the sequential ramp: that of the theme, and those of
// the palette
export const COLOUR_MAPS: { name: string; label: string }[] = [
  { name: 'studio', label: 'Of the theme' },
  ...Object.entries(colourMaps).map(([name, { title }]) => ({ name, label: title })),
];

// The colour map of all the maps of the Studio, a preference of the user
export type ColourChoice = { map: string; inverted: boolean };

const UNCHOSEN: ColourChoice = { map: 'studio', inverted: false };

const isChoice = (value: unknown): value is ColourChoice =>
  typeof value === 'object' &&
  value !== null &&
  typeof (value as ColourChoice).map === 'string' &&
  typeof (value as ColourChoice).inverted === 'boolean';

export function useColourMap(): ColourChoice {
  return usePreference('colour-map', isChoice, UNCHOSEN);
}

export function setColourMap(change: Partial<ColourChoice>): void {
  setPreference('colour-map', { ...preference('colour-map', isChoice, UNCHOSEN), ...change });
}

const themeStops = (tokens: Scheme, ramp: 'seq' | 'div'): Rgb[] =>
  Array.from({ length: STEPS }, (_, i) => rgb(tokens[`${ramp}${i}` as keyof Scheme]));

// The colours of a colour map as chosen: those of the theme for a map that
// is no longer known
export function stopsOf({ map, inverted }: ColourChoice, tokens: Scheme): Rgb[] {
  const stops = map in colourMaps ? colourMaps[map].colours.map(rgb) : themeStops(tokens, 'seq');
  return inverted ? stops.reverse() : stops;
}

// The ramp in use. It is another one as the theme, the scheme or the colour
// map changes, so what holds it is drawn again.
export function useRamp(diverging = false): Ramp {
  const tokens = useTokens();
  const chosen = useColourMap();
  return useMemo(
    () => rampOf(diverging ? themeStops(tokens, 'div') : stopsOf(chosen, tokens)),
    [diverging, tokens, chosen],
  );
}
