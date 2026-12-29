import { useEffect, useEffectEvent, type RefObject } from 'react';

// Acts on the wheel over an element, which then does not scroll the page
// (undefined: it does). React's own listener cannot stop the scrolling.
export function useWheel(
  element: RefObject<Element | null>,
  onWheel: ((event: WheelEvent) => void) | undefined,
): void {
  const acts = onWheel !== undefined;
  const onTurn = useEffectEvent((event: WheelEvent) => onWheel?.(event));
  useEffect(() => {
    const target = element.current;
    if (!target || !acts) return;
    const listener = (event: Event) => {
      event.preventDefault();
      onTurn(event as WheelEvent);
    };
    target.addEventListener('wheel', listener, { passive: false });
    return () => target.removeEventListener('wheel', listener);
  }, [element, acts]);
}
