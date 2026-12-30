import { useCallback, useRef } from 'react';

// Longer than the page needs to lay out a fold again (ms)
const SETTLED = 400;

// Keeps the head of a fold under the pointer while something folds or unfolds. Without this, the
// head moves up when something above it folds, and a pane that gets shorter scrolls back. For a
// moment the pane is scrolled so that the head stays in its place. If the pane is too short for
// that, the element `room` adds the missing height at its end. The added height goes away when the
// user scrolls back up.
export function useKeptInPlace() {
  const room = useRef<HTMLDivElement>(null);
  const shrinking = useRef<(() => void) | null>(null);
  const keep = useCallback((line: HTMLElement) => {
    const pane = scrollParent(line);
    const spacer = room.current;
    if (!pane || !spacer) return;
    const top = line.getBoundingClientRect().top;
    const end = performance.now() + SETTLED;
    // The height that must be added for the pane to be scrolled this far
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
    // The browser also tries to keep the scroll position, which would work against this
    pane.style.overflowAnchor = 'none';
    // First add enough height for everything that could fold, before the page is laid out again.
    // Otherwise the pane is too short for one frame and scrolls back, and the page flashes. The
    // first call of `follow`, before that frame is painted, reduces the height to what is needed.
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

// The nearest ancestor of an element that can scroll
function scrollParent(element: HTMLElement): HTMLElement | null {
  for (let at = element.parentElement; at; at = at.parentElement) {
    const { overflowY } = getComputedStyle(at);
    if (overflowY === 'auto' || overflowY === 'scroll') return at;
  }
  return null;
}
