// The colours in use, as values, for what draws with them on a canvas or
// makes a gradient of them: those of the theme and the scheme that mark the
// root of the page. What is styled by CSS uses the variables of the same
// names instead (see theme.ts).
import { useSyncExternalStore } from 'react';
import { THEMES, type Scheme } from './palette';

// The marks of the root: the theme (see theme.ts), and the scheme that
// Mantine sets, which an export makes light while it draws (see
// shared/figure)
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

// The tokens in use, followed as the theme or the scheme changes
export function useTokens(): Scheme {
  return useSyncExternalStore(followMarks, tokensInUse);
}
