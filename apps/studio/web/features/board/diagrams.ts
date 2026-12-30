// The position-velocity diagrams of a cut: the part of them that is shown,
// and the range of their colours.
import type { PVDiagram } from '@/entities/evaluation/views';

// The first and the last of the positions shown
type Span = [number, number];

// Their channels and their positions
export function shapeOf({ spectral, positions }: PVDiagram): [ny: number, nx: number] {
  return [spectral.length, positions.length];
}

// The positions within a reach of the middle of the cut, or without one,
// those on the cube, which have a value in some channel (null: none)
export function spanOf(pv: PVDiagram, reach: number | null): Span | null {
  const n = pv.positions.length;
  const isShown =
    reach === null
      ? (i: number) => pv.spectral.some((_, c) => Number.isFinite(pv.values[c * n + i]))
      : (i: number) => Math.abs(pv.positions[i]) <= reach + 1e-6;
  const [start, end] = [pv.positions.findIndex((_, i) => isShown(i)), lastIndex(n, isShown)];
  return start < 0 ? null : [start, end];
}

function lastIndex(n: number, is: (i: number) => boolean): number {
  let i = n - 1;
  while (i >= 0 && !is(i)) i--;
  return i;
}

const croppings = new WeakMap<PVDiagram, Map<string, PVDiagram>>();

// A diagram of some of its positions, kept with it: the same arrays as long as
// these are, so that their maps are drawn once
export function cropped(pv: PVDiagram, [start, end]: Span): PVDiagram {
  const n = pv.positions.length;
  const width = end - start + 1;
  if (width === n || end >= n) return pv;
  const kept = croppings.get(pv) ?? new Map<string, PVDiagram>();
  croppings.set(pv, kept);
  const key = `${start}:${end}`;
  if (!kept.has(key)) {
    const values = new Float32Array(pv.spectral.length * width);
    pv.spectral.forEach((_, c) =>
      values.set(pv.values.subarray(c * n + start, c * n + end + 1), c * width),
    );
    kept.set(key, { ...pv, values, positions: pv.positions.slice(start, end + 1) });
  }
  return kept.get(key)!;
}

const ranges = new WeakMap<PVDiagram, [number, number]>();

// From its median, that of the noise, to its brightest, as of a cube (see the
// server's cube_range), kept with it
export function diagramRange(pv: PVDiagram): [number, number] {
  const kept = ranges.get(pv);
  if (kept) return kept;
  const sorted = pv.values.filter(Number.isFinite).sort();
  const at = (fraction: number) => sorted[Math.floor(fraction * (sorted.length - 1))];
  const [middle, peak] = sorted.length ? [at(0.5), at(0.999)] : [0, 1];
  const range: [number, number] = [middle, peak > middle ? peak : middle + 1];
  ranges.set(pv, range);
  return range;
}
