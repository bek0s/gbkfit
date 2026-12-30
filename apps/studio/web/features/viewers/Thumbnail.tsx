// A map as a small picture, e.g. of a dataset in a list, or of a galaxy in the recipe of a fit.
//
// The colours are the colour map of the user, over the robust range of the values (see
// robustRange). They diverge about 0 for velocities relative to their median. A pixel without a
// value has the colour of the page.
//
// The first row is at the bottom, as on the sky. The pixels are sharp, and `ratio` is their height
// divided by their width.
import { useEffect, useRef } from 'react';
import { useRamp } from '@/shared/design/ramp';
import { paintRaster } from '@/shared/map/paint';
import { robustRange } from '@/shared/map/range';
import styles from './Thumbnail.module.css';

export function Thumbnail({
  values,
  width,
  height,
  diverging = false,
  ratio = 1,
  size = 44,
  label,
}: {
  values: Float32Array | null;
  width: number;
  height: number;
  diverging?: boolean;
  ratio?: number;
  size?: number;
  label: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const ramp = useRamp(diverging);
  useEffect(() => {
    if (!values || width * height !== values.length) return;
    const range = robustRange(values, diverging ? 'zero' : 'sequential');
    paintRaster(canvas.current!, { values, nx: width, ny: height }, { ramp, range });
  }, [values, width, height, diverging, ramp]);
  const scale = size / Math.max(width, height * ratio, 1);
  return (
    <span
      className={styles.thumbnail}
      role="img"
      aria-label={label}
      style={{ width: size, height: size }}
    >
      <canvas ref={canvas} style={{ width: width * scale, height: height * ratio * scale }} />
    </span>
  );
}
