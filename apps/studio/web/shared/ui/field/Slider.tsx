import type { PointerEvent, ReactNode } from 'react';
import { handleProps } from '../hooks/drag';
import styles from './Slider.module.css';

// The width of its knob, whose centre goes from half of it to half of it
// before the end (px)
const KNOB = 12;

// The place along a slider of a fraction of it, that of the centre of its
// knob
export function trackPlace(at: number): string {
  return `calc(${KNOB / 2}px + ${at} * (100% - ${KNOB}px))`;
}

// What makes a slider, or an element on it, drag along it: the fraction of
// the slider under the pointer. A press on the slider itself moves its knob
// there.
export function dragsAlong(onAt: (at: number) => void) {
  const move = (event: PointerEvent<HTMLElement>) => {
    const box = event.currentTarget.closest('[role="slider"]')!.getBoundingClientRect();
    onAt(Math.max(0, Math.min(1, (event.clientX - box.left - KNOB / 2) / (box.width - KNOB))));
  };
  return handleProps<HTMLElement>(
    move,
    (event) => event.currentTarget.role === 'slider' && move(event),
  );
}

// The way each arrow key moves the knob
const ARROWS: Record<string, number> = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 };

// A value on a track, its knob at a fraction of it: a drag or a click moves
// it, and, of one with a step, which is a fraction too, the arrow keys. What
// else is on the track, under the knob, is its children.
export function Slider({
  at,
  label,
  step,
  onAt,
  children,
}: {
  at: number;
  label?: string;
  step?: number;
  onAt: (at: number) => void;
  children?: ReactNode;
}) {
  return (
    <div
      className={styles.slider}
      role="slider"
      aria-label={label}
      aria-valuenow={at}
      tabIndex={step === undefined ? undefined : 0}
      onKeyDown={(event) => {
        const by = ARROWS[event.key];
        if (step === undefined || by === undefined) return;
        event.preventDefault();
        onAt(Math.max(0, Math.min(1, at + by * step)));
      }}
      {...dragsAlong(onAt)}
    >
      <div className={styles.fill} style={{ width: trackPlace(at) }} />
      {children}
      <div className={styles.knob} style={{ left: trackPlace(at) }} />
    </div>
  );
}
