// The theme of Mantine, made from the colours and the fonts of the Studio (see palette.ts and
// fonts.ts). Mantine gets the accent as its primary colour, the error colour as its red, and the
// greys of the theme as its greys. Its text sizes are those of the roles.
//
// The theme and the colour scheme are preferences of the user. The root element of the page names
// both, in data-theme and in data-mantine-color-scheme. Code that draws with the colours follows
// these two attributes (see tokens.ts).
import {
  Checkbox,
  createTheme,
  Slider,
  type CSSVariablesResolver,
  type MantineColorScheme,
  type MantineColorSchemeManager,
  type MantineColorsTuple,
} from '@mantine/core';
import {
  followPreferences,
  preference,
  setPreference,
  usePreference,
} from '@/shared/api/preferences';
import { FONTS, TYPE, typeVariables } from './fonts';
import { THEMES, variables, type Theme } from './palette';
import { THEME_MARK } from './tokens';

const tuple = (colours: string[]) => colours as unknown as MantineColorsTuple;
const px = (size: number) => `${size}px`;

export function mantineTheme({ dark, greys, shades }: Theme) {
  return createTheme({
    fontFamily: FONTS.sans,
    fontFamilyMonospace: FONTS.mono,
    fontSizes: {
      xs: px(TYPE.label.size),
      sm: px(TYPE.body.size),
      md: px(TYPE.body.size),
      lg: px(TYPE.subtitle.size),
      xl: px(TYPE.title.size),
    },
    lineHeights: {
      xs: `${TYPE.label.line}`,
      sm: `${TYPE.body.line}`,
      md: `${TYPE.body.line}`,
      lg: `${TYPE.subtitle.line}`,
      xl: `${TYPE.title.line}`,
    },
    colors: {
      accent: tuple(shades.accent),
      err: tuple(shades.err),
      // From the text of the dark scheme to its background
      dark: tuple([
        dark.fg,
        dark.fg2,
        dark.muted,
        dark.muted,
        dark.line2,
        dark.line,
        dark.raise,
        dark.panel2,
        dark.panel,
        dark.bg,
      ]),
      gray: tuple(greys),
    },
    primaryColor: 'accent',
    primaryShade: { light: 7, dark: 4 },
    black: dark['on-accent'],
    defaultRadius: 'sm',
    cursorType: 'pointer',
    // The tick of a checkbox uses the token for text on the accent, because Mantine computes its
    // own colour only once, for the light scheme. A slider uses the accent colour for marks,
    // because the accent colour for fills is too bright by day in some themes.
    components: {
      Checkbox: Checkbox.extend({
        vars: () => ({ root: { '--checkbox-icon-color': 'var(--on-accent)' } }),
      }),
      Slider: Slider.extend({ vars: () => ({ root: { '--slider-color': 'var(--accent)' } }) }),
    },
  });
}

// The colours of the components of Mantine are the tokens of the page
const components = {
  '--mantine-color-body': 'var(--raise)',
  '--mantine-color-text': 'var(--fg)',
  '--mantine-color-dimmed': 'var(--muted)',
  '--mantine-color-default': 'var(--field)',
  '--mantine-color-default-hover': 'var(--panel2)',
  '--mantine-color-default-color': 'var(--fg)',
  '--mantine-color-default-border': 'var(--line2)',
  '--mantine-color-placeholder': 'var(--muted)',
  '--mantine-color-anchor': 'var(--accent-text)',
  '--mantine-color-accent-text': 'var(--accent-text)',
  '--mantine-color-accent-outline': 'var(--accent-text)',
  '--mantine-color-error': 'var(--err)',
  // The accent fill under the pointer. The shade that Mantine would choose can be too close to the
  // colour of the text on it.
  '--mantine-color-accent-filled-hover': 'var(--accent-hover)',
  '--mantine-color-err-filled-hover': 'var(--err-hover)',
  '--mantine-color-success': 'var(--ok)',
  // The background of a disabled button. By night the colour of Mantine is that of the dialogs, on
  // which the button could not be seen.
  '--mantine-color-disabled': 'var(--line)',
  // The background of the selected row of a list and of a callout. It is transparent, so the
  // surface under it can be seen. The colour of Mantine is a dark accent that hides the surface.
  '--mantine-color-accent-light': 'var(--sel)',
  '--mantine-color-accent-light-hover': 'var(--sel-hover)',
  '--mantine-color-accent-light-color': 'var(--accent-text)',
};

export function resolver({ dark, light }: Theme): CSSVariablesResolver {
  return () => ({
    variables: typeVariables(),
    dark: { ...variables(dark), ...components },
    light: { ...variables(light), ...components },
  });
}

// The chosen theme. The first theme is used if none is chosen or the chosen one no longer exists.
const isText = (value: unknown): value is string => typeof value === 'string';
const themeOf = (id: string) => THEMES.find((theme) => theme.id === id) ?? THEMES[0];
const chosenTheme = () => themeOf(preference('theme', isText, THEMES[0].id));

export function setTheme(id: string): void {
  setPreference('theme', id);
}

export function useTheme(): Theme {
  return themeOf(usePreference('theme', isText, THEMES[0].id));
}

// Keep the name of the theme on the root element
const markRoot = () => document.documentElement.setAttribute(THEME_MARK, chosenTheme().id);
markRoot();
followPreferences(markRoot);

// The chosen colour scheme, in the form that Mantine needs to set and follow it. The default is
// 'auto', the scheme of the system. The scheme can also change in another page.
const SCHEMES: readonly MantineColorScheme[] = ['auto', 'light', 'dark'];
const isScheme = (value: unknown): value is MantineColorScheme =>
  SCHEMES.includes(value as MantineColorScheme);
const chosenScheme = () => preference('scheme', isScheme, 'auto');
let unfollowScheme = () => {};

export const schemeManager: MantineColorSchemeManager = {
  get: (fallback) => preference('scheme', isScheme, fallback),
  // A scheme that came from another page is already saved
  set: (scheme) => scheme !== chosenScheme() && setPreference('scheme', scheme),
  subscribe: (onUpdate) => {
    let last = chosenScheme();
    unfollowScheme = followPreferences(() => {
      if (chosenScheme() !== last) onUpdate((last = chosenScheme()));
    });
  },
  unsubscribe: () => unfollowScheme(),
  clear: () => setPreference('scheme', null),
};
