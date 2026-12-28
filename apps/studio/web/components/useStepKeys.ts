// The arrow keys (← and →) step through what a picture shows one of (e.g.
// the channels of a cube), by one, unless they move something else: a
// field, a slider, a tab, a choice, a menu (step null: they do nothing).
import { useEffect, useRef } from 'react';

const OTHERS = 'input, textarea, select, [role="slider"], [role="tablist"], [role="radiogroup"], [role="listbox"], [role="menu"]';

export function useStepKeys(step: ((by: number) => void) | null): void {
  const latest = useRef(step);
  latest.current = step;
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (latest.current === null || (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight')) return;
      const target = event.target as HTMLElement | null;
      if (target && (target.isContentEditable || target.closest(OTHERS))) return;
      event.preventDefault();
      latest.current(event.key === 'ArrowRight' ? 1 : -1);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
}
