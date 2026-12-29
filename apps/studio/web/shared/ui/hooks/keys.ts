// The keys pressed anywhere on the page.
import { useEffect, useEffectEvent, useId } from 'react';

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

// What has a use for Escape of its own: a field puts back what it had, a menu closes
const LEFT_BY_ESCAPE =
  'input:not([type="checkbox"], [type="radio"]), textarea, select, [contenteditable], [role="menu"], [role="listbox"]';

export const isDialogOpen = () =>
  document.querySelector('[role="dialog"][aria-modal="true"]') !== null;

// Those that Escape does something for now, the last to ask at the end
const escapes: string[] = [];

// What Escape does (null: nothing now). A press does one thing: what the last to ask does
// with it, unless a field, a menu or a dialog has a use for it.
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
