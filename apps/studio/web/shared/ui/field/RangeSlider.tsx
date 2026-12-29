import { RangeSlider as MantineRangeSlider } from '@mantine/core';

type End = number | null;

// The two ends of a range, from min to max: a handle at an end means no
// limit there, which is null. The ends of the track are marked as open, −∞
// and ∞, and so is one more value, e.g. 0. A value shows, formatted, as its
// handle is moved. It says the ends that moved alone, as the other can be
// finer than its steps, or beyond it.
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
  // Rounded as the slider gives both back, so that one that did not move is the same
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
