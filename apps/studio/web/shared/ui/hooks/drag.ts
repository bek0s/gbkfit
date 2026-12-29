import type { PointerEvent } from 'react';

// What makes an element a handle: it holds the pointer from where it is
// pressed until it is let go, and says where it is as it moves. No text is
// selected on the way, as the browser would then drag that text instead.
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
