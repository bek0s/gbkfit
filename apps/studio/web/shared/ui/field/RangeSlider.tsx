import { RangeSlider as MantineRangeSlider } from '@mantine/core';

type End = number | null;

// A slider for the two ends of a range. A handle at an end of the track means that there is no
// limit on that side, and gives null. The ends of the track are marked −∞ and ∞, and `mark` can be
// another marked value, e.g. 0. While a handle is moved, its value is shown.
//
// Only an end that the user has moved is given a new value. The other end can have a value between
// the steps of the slider, or beyond its track.
export function RangeSlider({
  label,
  min,
  max,
  step,
  value: [low, high],
  mark,
  format,
  onChange,
}: {
  label: string;
  min: number;
  max: number;
  step: number;
  value: [low: End, high: End];
  mark?: number;
  format: (value: number) => string;
  onChange: (moved: { low?: End; high?: End }) => void;
}) {
  // The slider returns both values rounded. They are rounded here in the same way, so that an end
  // that was not moved compares as equal.
  const precision = Math.max(0, -Math.floor(Math.log10(step)));
  const placed = (x: number) => Number(Math.min(max, Math.max(min, x)).toFixed(precision));
  const [least, most] = [placed(min), placed(max)];
  const [from, to] = [low === null ? least : placed(low), high === null ? most : placed(high)];
  return (
    <MantineRangeSlider
      size={2}
      thumbSize={14}
      color="var(--muted)"
      min={min}
      max={max}
      step={step}
      precision={precision}
      minRange={step}
      value={[from, to]}
      onChange={([a, b]) =>
        onChange({
          ...(a !== from && { low: a <= least ? null : a }),
          ...(b !== to && { high: b >= most ? null : b }),
        })
      }
      label={(x) => (x <= min || x >= max ? 'no limit' : format(x))}
      marks={[
        { value: min, label: '−∞' },
        ...(mark === undefined ? [] : [{ value: mark, label: format(mark) }]),
        { value: max, label: '∞' },
      ]}
      thumbFromLabel={`${label}: the low end`}
      thumbToLabel={`${label}: the high end`}
    />
  );
}
