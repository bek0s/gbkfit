import { RangeSlider as MantineRangeSlider } from '@mantine/core';

type Ends = [number | null, number | null];

// The two ends of a range, from min to max: a handle at an end means no
// limit there, which is null. The ends of the track are marked as open, −∞
// and ∞, and so is one more value, e.g. 0. A value shows, formatted, as its
// handle is moved.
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
  value: Ends;
  mark?: number;
  format: (value: number) => string;
  onChange: (value: Ends) => void;
}) {
  const within = (x: number) => Math.min(max, Math.max(min, x));
  return (
    <MantineRangeSlider
      size={2}
      thumbSize={14}
      color="var(--muted)"
      min={min}
      max={max}
      step={step}
      minRange={step}
      value={[low === null ? min : within(low), high === null ? max : within(high)]}
      onChange={([a, b]) => onChange([a <= min ? null : a, b >= max ? null : b])}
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
