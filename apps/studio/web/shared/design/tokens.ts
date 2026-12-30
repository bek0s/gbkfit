// The colours in use as values, for code that draws on a canvas or makes a gradient. Style sheets
// use the CSS variables of the same names instead (see theme.ts).
import { useSyncExternalStore } from 'react';
import { THEMES, type Scheme } from './palette';

// The attributes of the root element that name the theme and the scheme. Mantine sets the scheme.
// An export of a figure sets it to light while it draws (see shared/figure).
export const THEME_MARK = 'data-theme';
export const SCHEME_MARK = 'data-mantine-color-scheme';

function tokensInUse(): Scheme {
  const root = document.documentElement;
  const theme = THEMES.find(({ id }) => id === root.getAttribute(THEME_MARK)) ?? THEMES[0];
  return theme[root.getAttribute(SCHEME_MARK) === 'light' ? 'light' : 'dark'];
}

function followMarks(onChange: () => void): () => void {
  const observer = new MutationObserver(onChange);
  observer.observe(document.documentElement, {
    attributes: true,
    attributeFilter: [THEME_MARK, SCHEME_MARK],
  });
  return () => observer.disconnect();
}

// The tokens in use, for a component that is drawn again when the theme or the scheme changes
export function useTokens(): Scheme {
  return useSyncExternalStore(followMarks, tokensInUse);
}
