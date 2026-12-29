// The numbers of a plot, hung about it: the round values of its two axes, and
// lines across it at those of the values. They are drawn in the svg of the
// plot, from its top left.
import type { ComponentProps } from 'react';
import styles from './Axes.module.css';
import { tickText } from './ticks';

// The gap between a number and the plot, and from a number up to the middle of
// its line (px)
const BESIDE = 6;
const TO_MIDDLE = 4;

// How far under the plot the numbers of its axis are, and what they are of (px)
const NUMBERS = 15;
const TITLE = 30;

// The room at an end in which a number starts there, or ends there, not to
// reach beyond it (px)
const END = 12;

// A text of the kind of the numbers
export const AxisText = (props: ComponentProps<'text'>) => (
  <text className={styles.number} {...props} />
);

export function ValueAxis({
  ticks,
  yOf,
  width,
  strong = 0,
  hasLines = true,
}: {
  ticks: number[];
  yOf: (value: number) => number;
  // That of the plot
  width: number;
  // The value whose line is stronger, that of nothing (null: none)
  strong?: number | null;
  hasLines?: boolean;
}) {
  return ticks.map((value) => (
    <g key={value}>
      {hasLines && (
        <line
          className={value === strong ? styles.strong : styles.line}
          x1={0}
          x2={width}
          y1={yOf(value)}
          y2={yOf(value)}
        />
      )}
      <AxisText x={-BESIDE} y={yOf(value) + TO_MIDDLE} textAnchor="end">
        {tickText(value, ticks)}
      </AxisText>
    </g>
  ));
}

export function BottomAxis({
  ticks,
  xOf,
  size: [width, height],
  textOf,
  title,
  keepsIn = 'both',
}: {
  ticks: number[];
  xOf: (value: number) => number;
  // That of the plot
  size: [width: number, height: number];
  textOf: (value: number) => string;
  title: string;
  // The ends beyond which no number reaches
  keepsIn?: 'both' | 'end' | 'none';
}) {
  const anchorOf = (x: number) => {
    if (keepsIn === 'both' && x < END) return 'start';
    return keepsIn !== 'none' && x > width - END ? 'end' : 'middle';
  };
  return (
    <>
      {ticks.map((value) => (
        <AxisText key={value} x={xOf(value)} y={height + NUMBERS} textAnchor={anchorOf(xOf(value))}>
          {textOf(value)}
        </AxisText>
      ))}
      <AxisText x={width / 2} y={height + TITLE} textAnchor="middle">
        {title}
      </AxisText>
    </>
  );
}
