// The keys pressed anywhere on the page.
import { useEffect, useEffectEvent } from 'react';

// Whether a key goes with one that makes it a command of the browser, e.g.
// Alt+Left, back
export function isShortcut({
  ctrlKey,
  metaKey,
  altKey,
}: {
  ctrlKey: boolean;
  metaKey: boolean;
  altKey: boolean;
}): boolean {
  return ctrlKey || metaKey || altKey;
}

// Acts on each key pressed on the page (null: not now)
export function useWindowKey(onKey: ((event: KeyboardEvent) => void) | null): void {
  const listens = onKey !== null;
  const onKeyDown = useEffectEvent((event: KeyboardEvent) => onKey?.(event));
  useEffect(() => {
    if (!listens) return;
    const listener = (event: KeyboardEvent) => onKeyDown(event);
    window.addEventListener('keydown', listener);
    return () => window.removeEventListener('keydown', listener);
  }, [listens]);
}

// Acts on a key pressed with Ctrl (or Cmd), in place of what the browser
// does with it, if it is one of its own, which act then says
export function useControlKeys(act: (key: string, event: KeyboardEvent) => boolean): void {
  useWindowKey((event) => {
    if ((event.ctrlKey || event.metaKey) && act(event.key.toLowerCase(), event))
      event.preventDefault();
  });
}

// What Escape does (null: nothing now)
export function useEscape(onEscape: (() => void) | null): void {
  useWindowKey(onEscape && ((event) => event.key === 'Escape' && onEscape()));
}

// What has a use for the arrow keys of its own
const MOVED_BY_ARROWS =
  'input, textarea, select, [role="slider"], [role="tablist"], [role="radiogroup"], [role="listbox"], [role="menu"]';

// The left and right arrows step through what a picture shows one of, e.g.
// the channels of a cube (null: they do nothing)
export function useStepKeys(onStep: ((by: number) => void) | null): void {
  useWindowKey(
    onStep &&
      ((event) => {
        const by = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
        if (by === undefined || isShortcut(event)) return;
        const target = event.target as HTMLElement | null;
        if (target && (target.isContentEditable || target.closest(MOVED_BY_ARROWS))) return;
        event.preventDefault();
        onStep(by);
      }),
  );
}
