// Pixel numbers along the left and the bottom edge of a map, for the shown part of the map. Each
// number stands at the middle of its pixel.
import { ticks } from '@/shared/plot/ticks';
import styles from './PixelNumbers.module.css';
import { useMapPixels } from './pixels';

const MOST = 5;

export function PixelNumbers() {
  const {
    shape: [ny, nx],
    shown: [x0, x1, y0, y1],
  } = useMapPixels();
  return (
    <div className={styles.numbers} aria-hidden="true">
      {numbersOf(x0, x1, nx).map(({ at, place }) => (
        <span key={`x${at}`} data-axis="x" style={{ left: place }}>
          {at}
        </span>
      ))}
      {numbersOf(y0, y1, ny).map(({ at, place }) => (
        <span key={`y${at}`} data-axis="y" style={{ bottom: place }}>
          {at}
        </span>
      ))}
    </div>
  );
}

function numbersOf(first: number, last: number, size: number) {
  return ticks(Math.max(0, first), Math.min(size - 1, last), MOST)
    .filter(Number.isInteger)
    .map((at) => ({ at, place: `${(100 * (at - first + 0.5)) / (last - first + 1)}%` }));
}
