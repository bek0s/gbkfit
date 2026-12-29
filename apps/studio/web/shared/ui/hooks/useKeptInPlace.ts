import { useCallback, useRef } from 'react';

// Longer than what folds takes to be laid out again (ms)
const SETTLED = 400;

// Keeps a line that folds or unfolds something where it is in the pane that it
// scrolls in, under the pointer: else what folds above it moves it up, and a pane
// that gets shorter scrolls back. For a moment the pane follows the line, with
// room under all that it shows if it needs it, in the element of `room`, which
// goes as the pane is scrolled back up.
export function useKeptInPlace() {
  const room = useRef<HTMLDivElement>(null);
  const shrinking = useRef<(() => void) | null>(null);
  const keep = useCallback((line: HTMLElement) => {
    const pane = scrollParent(line);
    const spacer = room.current;
    if (!pane || !spacer) return;
    const top = line.getBoundingClientRect().top;
    const end = performance.now() + SETTLED;
    // The room that the pane needs to be scrolled so far: none at its top
    const roomFor = (scroll: number) =>
      scroll > 0
        ? Math.max(0, scroll + pane.clientHeight - (pane.scrollHeight - spacer.offsetHeight))
        : 0;
    const follow = () => {
      const scroll = pane.scrollTop + line.getBoundingClientRect().top - top;
      spacer.style.height = `${roomFor(scroll)}px`;
      pane.scrollTop = scroll;
      if (performance.now() < end) requestAnimationFrame(follow);
      else pane.style.overflowAnchor = '';
    };
    // The browser's own anchoring of the scroll would fight it
    pane.style.overflowAnchor = 'none';
    // Room at once for all that could fold, before it is laid out again: else the
    // pane, shorter than its scroll, is scrolled back for a frame, and what is
    // under the pointer flashes. The first follow, before the frame is painted,
    // leaves only the room needed.
    spacer.style.height = `${spacer.offsetHeight + pane.scrollHeight}px`;
    requestAnimationFrame(follow);
    if (shrinking.current) pane.removeEventListener('scroll', shrinking.current);
    const shrink = () => {
      if (performance.now() < end) return;
      const next = Math.min(spacer.offsetHeight, roomFor(pane.scrollTop));
      spacer.style.height = `${next}px`;
      if (next === 0) pane.removeEventListener('scroll', shrink);
    };
    shrinking.current = shrink;
    pane.addEventListener('scroll', shrink);
  }, []);
  return { room, keep };
}

// The nearest ancestor of an element that scrolls
function scrollParent(element: HTMLElement): HTMLElement | null {
  for (let at = element.parentElement; at; at = at.parentElement) {
    const { overflowY } = getComputedStyle(at);
    if (overflowY === 'auto' || overflowY === 'scroll') return at;
  }
  return null;
}
