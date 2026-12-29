import { useRef, type MouseEvent, type PointerEvent } from 'react';
import { snap } from '@/shared/lib/values';
import styles from './useScrub.module.css';

// What makes an element, e.g. the label of a number, drag a value sideways:
// its span across 200 pixels, rounded. A click without a drag stays a click,
// e.g. of the row it is in; a drag is no click.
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
