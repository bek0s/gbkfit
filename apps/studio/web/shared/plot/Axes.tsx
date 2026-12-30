// The numbers along the two axes of a plot, and the lines across the plot at the values. They are
// drawn in the svg of the plot, whose origin is the top left of the plot.
import type { ComponentProps } from 'react';
import styles from './Axes.module.css';
import { tickText } from './ticks';

// The gap between a number and the plot, and the shift that centres a number on its line (px)
const BESIDE = 6;
const TO_MIDDLE = 4;

// How far under the plot the numbers and the title of the axis are (px)
const NUMBERS = 15;
const TITLE = 30;

// A number closer to an end of the axis than this does not reach beyond the end (px)
const END = 12;

// A text in the style of the numbers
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
  // The width of the plot
  width: number;
  // The value with a stronger line, normally 0; null if no value has one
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
  // The size of the plot
  size: [width: number, height: number];
  textOf: (value: number) => string;
  title: string;
  // The ends of the axis that no number reaches beyond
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
