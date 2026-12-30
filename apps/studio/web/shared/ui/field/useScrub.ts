import { useRef, type MouseEvent, type PointerEvent } from 'react';
import { snap } from '@/shared/lib/values';
import styles from './useScrub.module.css';

// The handlers that let the user change a number by dragging an element sideways, e.g. the label of
// the number. A drag over 200 pixels goes through the whole span. The values are rounded. A press
// without a drag still counts as a click, e.g. on the row, but a drag does not.
export function useScrub(
  value: number | undefined,
  span: [number, number],
  onChange: (value: number) => void,
) {
  const start = useRef<{ x: number; v: number } | null>(null);
  const dragged = useRef(false);
  return {
    className: styles.handle,
    title: 'Drag sideways to change it',
    onPointerDown: (event: PointerEvent<HTMLElement>) => {
      start.current = { x: event.clientX, v: value ?? 0 };
      dragged.current = false;
      event.currentTarget.setPointerCapture(event.pointerId);
      event.preventDefault();
    },
    onPointerMove: (event: PointerEvent<HTMLElement>) => {
      const s = start.current;
      if (!s || !(event.buttons & 1)) return;
      if (!dragged.current && Math.abs(event.clientX - s.x) < 3) return;
      dragged.current = true;
      onChange(snap(s.v + ((event.clientX - s.x) / 200) * (span[1] - span[0]), span));
    },
    onPointerUp: () => {
      start.current = null;
    },
    onClick: (event: MouseEvent<HTMLElement>) => {
      if (dragged.current) event.stopPropagation();
    },
  };
}
