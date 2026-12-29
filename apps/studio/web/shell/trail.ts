// Where the page is among the addresses it was at, as the browser keeps
// them, for the arrows of the bar: the entry shown and the last one made,
// by number (0: that the page started at). An entry keeps its number (as
// the state of the browser's history), and the tab the last one, so that
// both outlive a reload.
import { useCallback, useState } from 'react';

const LAST = 'gbkfit-studio:last-entry';

const numberOf = (state: unknown): number | undefined =>
  (state as { entry?: number } | null)?.entry;

function start(): { at: number; last: number } {
  const at = numberOf(window.history.state) ?? 0;
  window.history.replaceState({ entry: at }, '');
  return { at, last: Math.max(at, Number(sessionStorage.getItem(LAST))) };
}

export function useTrail() {
  const [trail, setTrail] = useState(start);
  const made = useCallback((at: number) => {
    sessionStorage.setItem(LAST, String(at));
    setTrail({ at, last: at });
  }, []);
  // Go to an address: an entry after the one shown
  const push = useCallback(
    (address: string) => {
      const at = (numberOf(window.history.state) ?? 0) + 1;
      window.history.pushState({ entry: at }, '', address);
      made(at);
    },
    [made],
  );
  // The browser went to another entry: one made before, or one of an
  // address that was typed, which has no number yet
  const moved = useCallback(() => {
    const at = numberOf(window.history.state);
    if (at !== undefined) setTrail(({ last }) => ({ at, last }));
    else
      setTrail((was) => {
        const next = was.at + 1;
        window.history.replaceState({ entry: next }, '');
        sessionStorage.setItem(LAST, String(next));
        return { at: next, last: next };
      });
  }, []);
  return { canGoBack: trail.at > 0, canGoForward: trail.at < trail.last, push, moved };
}
