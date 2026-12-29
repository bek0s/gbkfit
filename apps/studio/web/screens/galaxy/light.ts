// How the light of a galaxy is drawn, on every view of it: from none to
// its peak, on a scale (see Scale): linear, or, for its faint parts, its
// square root, or its logarithm, over DECADES below its peak.
import type { Scale } from '../../components/ColourBar';

const DECADES = 4;

// The scales, as a menu offers them
export const LIGHT_SCALES: { value: Scale; label: string }[] = [
  { value: 'linear', label: 'Linear' },
  { value: 'sqrt', label: 'Square root' },
  { value: 'log', label: 'Logarithmic' },
];

// A light of a peak on a scale: a value on it (none of no light), the range
// of its colours there, and the values at the ends of its colour bar
export function lightOn(
  scale: Scale,
  peak: number,
): { on: (value: number) => number; range: [number, number]; bar: [number, number] } {
  const top = Math.max(peak, 1e-30);
  const floor = scale === 'log' ? top * 10 ** -DECADES : 0;
  const scaled = (value: number) =>
    scale === 'linear'
      ? value
      : scale === 'sqrt'
        ? Math.sqrt(value)
        : Math.log10(Math.max(value, floor));
  return {
    on: (value) => (value > 0 ? scaled(value) : NaN),
    range: [scaled(floor), scaled(top)],
    bar: [floor, top],
  };
}
