// The colours of the maps. A sequential ramp goes from low to high values. It is the colour map of
// the theme or another one that the user has chosen, and can be inverted. A diverging ramp always
// comes from the theme, because its middle stands for a value, e.g. 0.
import { useMemo } from 'react';
import { preference, setPreference, usePreference } from '@/shared/api/preferences';
import { colourMaps, STEPS, type Scheme } from './palette';
import { useTokens } from './tokens';

// Red, green and blue, from 0 to 255
export type Rgb = [number, number, number];

export interface Ramp {
  // The colours at even steps, from low to high
  stops: Rgb[];
  // The colours at LEVELS even steps, each as the four bytes of a pixel of a canvas
  table: Uint32Array;
}

// More steps than the eye can tell apart
const LEVELS = 1024;

// The numbers of a colour written as #rrggbb
export function rgb(hex: string): Rgb {
  const channel = (i: number) => parseInt(hex.slice(i, i + 2), 16);
  return [channel(1), channel(3), channel(5)];
}

// A colour as the four bytes of a pixel of a canvas
export const packed = ([r, g, b]: Rgb): number => ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0;

export const cssColour = (colour: Rgb): string => `rgb(${colour.join(', ')})`;

// A CSS gradient from left to right, from colours at even steps
export const gradientOf = (colours: Rgb[]): string =>
  `linear-gradient(to right, ${colours.map(cssColour).join(', ')})`;

// The colour at a place in a ramp, given as a fraction from 0 to 1
export function colourAt(stops: Rgb[], fraction: number): Rgb {
  const t = Math.min(1, Math.max(0, fraction)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(t));
  const mixed = (k: number) => Math.round(stops[i][k] + (stops[i + 1][k] - stops[i][k]) * (t - i));
  return [mixed(0), mixed(1), mixed(2)];
}

// The colours of a ramp at even steps, as the bytes of pixels
function tableOf(stops: Rgb[], levels: number): Uint32Array {
  return Uint32Array.from({ length: levels }, (_, k) => packed(colourAt(stops, k / (levels - 1))));
}

const rampOf = (stops: Rgb[]): Ramp => ({ stops, table: tableOf(stops, LEVELS) });

// The colour maps that the user can choose from
export const COLOUR_MAPS: { name: string; label: string }[] = [
  { name: 'studio', label: 'Of the theme' },
  ...Object.entries(colourMaps).map(([name, { title }]) => ({ name, label: title })),
];

// The colour map of all the maps in the Studio, which is a preference of the user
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

// Whether a choice is the colour map of the theme as it is. A map that no longer exists stands for
// it too.
export const isOfTheme = ({ map, inverted }: ColourChoice): boolean =>
  !(map in colourMaps) && !inverted;

const themeStops = (tokens: Scheme, ramp: 'seq' | 'div'): Rgb[] =>
  Array.from({ length: STEPS }, (_, i) => rgb(tokens[`${ramp}${i}` as keyof Scheme]));

// The colours of the chosen colour map
export function stopsOf({ map, inverted }: ColourChoice, tokens: Scheme): Rgb[] {
  const stops = map in colourMaps ? colourMaps[map].colours.map(rgb) : themeStops(tokens, 'seq');
  return inverted ? stops.reverse() : stops;
}

// The ramp in use. It changes with the theme, the scheme and the colour map, so a component that
// uses it is then drawn again.
export function useRamp(diverging = false): Ramp {
  const tokens = useTokens();
  const chosen = useColourMap();
  return useMemo(
    () => rampOf(diverging ? themeStops(tokens, 'div') : stopsOf(chosen, tokens)),
    [diverging, tokens, chosen],
  );
}
