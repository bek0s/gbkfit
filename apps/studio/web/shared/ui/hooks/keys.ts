// Keys that work anywhere on the page.
import { useEffect, useEffectEvent, useId } from 'react';

// Whether a key is pressed together with Ctrl, Cmd or Alt, which makes it a command of the browser,
// e.g. Alt+Left to go back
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

// Call a function for each key that is pressed on the page. null switches this off.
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

// Call `act` for each key that is pressed with Ctrl or Cmd. If `act` returns true, the browser does
// not do its own action for the key.
export function useControlKeys(act: (key: string, event: KeyboardEvent) => boolean): void {
  useWindowKey((event) => {
    if ((event.ctrlKey || event.metaKey) && act(event.key.toLowerCase(), event))
      event.preventDefault();
  });
}

// The elements that use Escape themselves. A field puts back its old value, and a menu closes.
const LEFT_BY_ESCAPE =
  'input:not([type="checkbox"], [type="radio"]), textarea, select, [contenteditable], [role="menu"], [role="listbox"]';

export const isDialogOpen = () =>
  document.querySelector('[role="dialog"][aria-modal="true"]') !== null;

// The components that currently wait for Escape, the latest at the end
const escapes: string[] = [];

// Call a function when the user presses Escape. null switches this off. One press does one thing:
// only the latest component that waits for Escape is called, and none if a field, a menu or a
// dialog uses the key.
export function useEscape(onEscape: (() => void) | null): void {
  const id = useId();
  const isAsked = onEscape !== null;
  useEffect(() => {
    if (!isAsked) return;
    escapes.push(id);
    return () => void escapes.splice(escapes.indexOf(id), 1);
  }, [isAsked, id]);
  useWindowKey(
    onEscape &&
      ((event) => {
        if (event.key !== 'Escape' || event.defaultPrevented || escapes.at(-1) !== id) return;
        if ((event.target as HTMLElement).closest?.(LEFT_BY_ESCAPE) || isDialogOpen()) return;
        event.preventDefault();
        onEscape();
      }),
  );
}

// The elements that use the arrow keys themselves
const MOVED_BY_ARROWS =
  'input, textarea, select, [role="slider"], [role="tablist"], [role="radiogroup"], [role="listbox"], [role="menu"]';

// Let the left and right arrow keys step through what a picture shows, e.g. the channels of a cube.
// null switches this off.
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
