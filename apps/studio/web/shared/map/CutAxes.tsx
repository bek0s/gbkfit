// The numbers of the axes of a cut drawn as a map: under it its offsets, and
// hung at its left, if it is the first of its row, what is up it (its
// channels, with their unit).
import { short } from '@/shared/lib/format';
import { HANG } from '@/shared/plot/frame';
import { ticks, tickText } from '@/shared/plot/ticks';
import styles from './CutAxes.module.css';

// Their height under the map (px)
export const CUT_FOOT = 20;

// The least room of a number, across and up, and about half the width of one
// of its characters (px)
const ACROSS = 80;
const UP = 45;
const HALF_CHARACTER = 3.4;

type Ends = [number, number];

// The round values between the ends of an axis, which can fall
function marksOf(ends: Ends, count: number): number[] {
  const [low, high] = [Math.min(...ends), Math.max(...ends)];
  return ticks(low, high, count).filter((value) => value >= low && value <= high);
}

const placeOn = (value: number, [from, to]: Ends) => (value - from) / (to - from);

export function CutAxes({
  size: [width, height],
  across,
  up,
  unit,
  upUnit,
}: {
  // That of the map on the page, in px
  size: [number, number];
  // The values at the outer edges of its first and last pixels
  across: Ends;
  up: Ends | null;
  unit: string;
  upUnit: string;
}) {
  return (
    <svg className={styles.axes} width={width} height={CUT_FOOT} aria-hidden="true">
      {marksOf(across, Math.max(2, Math.floor(width / ACROSS))).map((value) => {
        const text = `${short(value)}${unit}`;
        const half = HALF_CHARACTER * text.length;
        return (
          <text
            key={value}
            x={Math.min(width - half, Math.max(half, placeOn(value, across) * width))}
            y={15}
            textAnchor="middle"
          >
            {text}
          </text>
        );
      })}
      {up &&
        marksOf(up, Math.max(2, Math.floor(height / UP))).map((value, _, all) => (
          <text key={value} x={-6} y={-placeOn(value, up) * height + 4} textAnchor="end">
            {tickText(value, all)}
          </text>
        ))}
      {up && (
        <text
          x={-HANG + 13}
          y={-height / 2}
          transform={`rotate(-90 ${-HANG + 13} ${-height / 2})`}
          textAnchor="middle"
        >
          {upUnit}
        </text>
      )}
    </svg>
  );
}
