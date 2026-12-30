// The colours of the Studio. Each theme has a dark and a light scheme, and themes.json is the only
// place where their colours are set. The file is made by the generator in apps/studio/palette
// (python -m palette) or edited by hand. tests/test_palette.py checks that the contrasts are high
// enough.
//
// Each colour is a token. The page has the tokens of the scheme in use as CSS variables, e.g. --bg
// and --accent, and Mantine uses them too (see theme.ts).
import palette from './themes.json';

// The colours of a ramp, from step 0 to step 16
type Steps<P extends string> = Record<
  `${P}${0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16}`,
  string
>;

// The tokens of a scheme
export type Scheme = {
  // The surfaces: the window, the input fields, the panels, the bars within panels, and what is
  // raised above a bar
  bg: string;
  field: string;
  panel: string;
  panel2: string;
  raise: string;
  // The lines between surfaces, and the stronger lines around fields
  line: string;
  line2: string;
  // The text, the text that matters less (e.g. a tab that is not chosen), and the quiet text (e.g.
  // a unit or a caption)
  fg: string;
  fg2: string;
  muted: string;
  // The accent marks what is chosen or focused. It has a colour for marks such as lines and
  // sliders, one for fills such as buttons, one for text, and one for text on its fills. By day the
  // marks and the fills are brighter than the text.
  accent: string;
  'accent-fill': string;
  'accent-text': string;
  'on-accent': string;
  // Success, warnings and errors, as text
  ok: string;
  warn: string;
  err: string;
  // Success, warnings and errors, as fills and marks, and the text on the fills
  'ok-fill': string;
  'warn-fill': string;
  'on-warn': string;
  'err-fill': string;
  'on-err': string;
  // The fills under the pointer
  'accent-hover': string;
  'err-hover': string;
  // The selected rows and texts
  sel: string;
  'sel-hover': string;
  // The shadow of what floats over the page, the dimming of the pixels outside a crop, and a hint
  // over a map
  shadow: string;
  dim: string;
  'hint-bg': string;
  'hint-fg': string;
  // What the light of a component consists of: lines, a continuum, or dust
  'role-line': string;
  'role-continuum': string;
  'role-dust': string;
  // Things that only differ by their colour, e.g. the components of a galaxy and their curves
  cat1: string;
  cat2: string;
  cat3: string;
  cat4: string;
  cat5: string;
  cat6: string;
} & Steps<'seq'> &
  Steps<'div'>;

// A theme. `greys` are the greys of the light scheme, and `shades` the accent and the error colour.
// Each list has the ten steps that Mantine needs, from light to dark. Mantine uses the fifth step
// in the dark scheme and the eighth in the light scheme (see theme.ts).
export interface Theme {
  id: string;
  label: string;
  dark: Scheme;
  light: Scheme;
  greys: string[];
  shades: { accent: string[]; err: string[] };
}

// The themes. The first one is the default.
export const THEMES = palette.themes as Theme[];

// The colours of the parts of a model, in the order in which the parts get them. The first category
// colour of a theme is close to the accent, which marks what is chosen, so it comes last and is
// rarely used.
const PIECE_COLOURS = ['cat2', 'cat3', 'cat4', 'cat5', 'cat6', 'cat1'];

// The token for the colour of the part with an index
export const pieceColour = (i: number) => PIECE_COLOURS[i % PIECE_COLOURS.length];

// The number of colours in a ramp of the maps
export const STEPS = Object.keys(THEMES[0].dark).filter((name) => /^seq\d+$/.test(name)).length;

// The colour maps that the user can choose besides the one of the theme. They were published with
// Matplotlib, by Crameri and with cmocean. Their lightness rises evenly, so they can also be read
// with colour blindness and in a grey print. The colours go from dark to light and are the same in
// every theme.
export const colourMaps = palette.maps as Record<string, { title: string; colours: string[] }>;

// The CSS variables of a scheme, e.g. --bg
export function variables(scheme: Scheme): Record<string, string> {
  return Object.fromEntries(Object.entries(scheme).map(([name, value]) => [`--${name}`, value]));
}
