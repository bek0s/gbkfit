// The colours of the light of a galaxy, the same in all its views. They run from no light to the
// peak, on a linear, a square root or a logarithmic scale. The last two show faint parts better.
import type { Scale } from '@/shared/map/scale';

// The logarithmic scale covers this many decades below the peak
const DECADES = 4;

// The scales, for a menu
export const LIGHT_SCALES: { value: Scale; label: string }[] = [
  { value: 'linear', label: 'Linear' },
  { value: 'sqrt', label: 'Square root' },
  { value: 'log', label: 'Logarithmic' },
];

// How a light with this peak is drawn. `on` puts a value on the scale (NaN if there is no light),
// `range` is the range of the colours on the scale, and `bar` has the values at the ends of the
// colour bar.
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
