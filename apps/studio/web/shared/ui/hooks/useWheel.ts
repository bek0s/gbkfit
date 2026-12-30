import { useEffect, useEffectEvent, type RefObject } from 'react';

// Call a function when the wheel turns over an element. The page then does not scroll. Without a
// function it scrolls as usual. A listener of React cannot stop the scrolling.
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
