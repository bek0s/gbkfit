import type { PointerEvent, ReactNode } from 'react';
import { handleProps } from '../hooks/drag';
import { isShortcut } from '../hooks/keys';
import styles from './Slider.module.css';

// The width of the knob (px). The middle of the knob stays half a knob away from both ends of the
// slider.
const KNOB = 12;

// The CSS position for a place on the slider, given as a fraction. The middle of the knob is there.
export function trackPlace(at: number): string {
  return `calc(${KNOB / 2}px + ${at} * (100% - ${KNOB}px))`;
}

// The handlers that let the user drag along a slider. They work on the slider itself and on
// elements within it, and give the place under the pointer as a fraction. A press on the slider
// itself moves the knob there.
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

// The steps that each key moves the knob. Home and End move it to the ends of the track.
const KEYS: Record<string, number> = {
  ArrowRight: 1,
  ArrowUp: 1,
  ArrowLeft: -1,
  ArrowDown: -1,
  PageUp: 10,
  PageDown: -10,
  Home: -Infinity,
  End: Infinity,
};

// A slider whose knob is at a fraction `at` of the track. A drag, a click or a key moves the knob.
// The children are drawn on the track, under the knob.
export function Slider({
  at,
  label,
  value,
  range: [least, most],
  step,
  isTabStop = true,
  onAt,
  children,
}: {
  at: number;
  label: string;
  // The value at the knob, for screen readers; undefined if there is none yet
  value: number | undefined;
  range: [number, number];
  // The fraction of the track that an arrow key moves the knob
  step: number;
  isTabStop?: boolean;
  onAt: (at: number) => void;
  children?: ReactNode;
}) {
  return (
    <div
      className={styles.slider}
      role="slider"
      aria-label={label}
      aria-valuemin={least}
      aria-valuemax={most}
      aria-valuenow={value && Number(value.toPrecision(6))}
      tabIndex={isTabStop ? 0 : -1}
      onKeyDown={(event) => {
        const by = KEYS[event.key];
        if (by === undefined || isShortcut(event)) return;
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
