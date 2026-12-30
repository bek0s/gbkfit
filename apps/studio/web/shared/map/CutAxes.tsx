// The numbers along the axes of a cut that is drawn as a map: the offsets along the cut under the
// map, and the channels with their unit at the left. Only the first map of a row has the numbers at
// the left.
import { short } from '@/shared/lib/format';
import { HANG } from '@/shared/plot/frame';
import { ticks, tickText } from '@/shared/plot/ticks';
import styles from './CutAxes.module.css';

// The height of the numbers under the map (px)
export const CUT_FOOT = 20;

// The least space between two numbers, across and up, and half the approximate width of a character
// (px)
const ACROSS = 80;
const UP = 45;
const HALF_CHARACTER = 3.4;

type Ends = [number, number];

// The round values between the two ends of an axis. The first end can be the higher one.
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
  // The size of the map on the page (px)
  size: [number, number];
  // The values at the outer edges of the first and the last pixel; null if the axis has no numbers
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
