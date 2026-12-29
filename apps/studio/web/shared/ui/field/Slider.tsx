import type { PointerEvent, ReactNode } from 'react';
import { handleProps } from '../hooks/drag';
import { isShortcut } from '../hooks/keys';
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

// How many steps each key moves the knob; Home and End, to the ends of the track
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

// A value on a track, its knob at a fraction of it: a drag, a click or a key
// moves it. What else is on the track, under the knob, is its children.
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
  // The value at the knob, for a screen reader (undefined: none yet)
  value: number | undefined;
  range: [number, number];
  // How far an arrow key moves the knob, a fraction too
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
