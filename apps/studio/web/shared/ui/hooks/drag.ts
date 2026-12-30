import type { PointerEvent } from 'react';

// The handlers that make an element a handle. The element keeps the pointer from the press until it
// is let go, and `onDrag` is called with every move. The drag must not select text, because the
// browser would then drag the text instead.
export function handleProps<E extends Element>(
  onDrag: (event: PointerEvent<E>) => void,
  onPress?: (event: PointerEvent<E>) => void,
) {
  return {
    onPointerDown: (event: PointerEvent<E>) => {
      if (event.button !== 0) return;
      event.preventDefault();
      event.stopPropagation();
      event.currentTarget.setPointerCapture(event.pointerId);
      onPress?.(event);
    },
    onPointerMove: (event: PointerEvent<E>) => {
      if (event.currentTarget.hasPointerCapture(event.pointerId)) onDrag(event);
    },
  };
}
