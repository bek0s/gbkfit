// The position-velocity diagrams of a cut: which positions are shown, and the range of the colours
import type { PVDiagram } from '@/entities/evaluation/views';

// The first and the last position shown
type Span = [number, number];

// The number of channels and the number of positions
export function shapeOf({ spectral, positions }: PVDiagram): [ny: number, nx: number] {
  return [spectral.length, positions.length];
}

// The positions within the reach of a cut from its middle. If the reach is null, the positions on
// the cube, which have a value in some channel. Null if there are none.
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

// A part of a diagram along its positions. It is kept with the diagram: the same arrays come back
// each time, so that a map draws them once.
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

// The range of the colours of a diagram, from its median, which is that of the noise, to nearly its
// brightest value. A cube has its range in the same way (see cube_range of the server). The range
// is kept with the diagram.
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
