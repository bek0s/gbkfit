// A slider of a range (of Mantine; see theme.ts), as the Studio has them:
// from min to max, a handle at an end means no limit there (null).
import { RangeSlider } from '@mantine/core';

// Its ends are marked as open (−∞ and ∞), and so is a mark (e.g. 0); its
// values show, formatted, as a handle is moved.
export function ValueRange({
  min,
  max,
  step,
  value,
  onChange,
  format,
  mark,
  label,
}: {
  min: number;
  max: number;
  step: number;
  value: [number | null, number | null];
  onChange: (value: [number | null, number | null]) => void;
  format: (value: number) => string;
  mark?: number;
  label: string;
}) {
  const [low, high] = value;
  const clamp = (x: number) => Math.min(max, Math.max(min, x));
  return (
    <RangeSlider
      min={min}
      max={max}
      step={step}
      minRange={step}
      value={[low === null ? min : clamp(low), high === null ? max : clamp(high)]}
      onChange={([a, b]) => onChange([a <= min ? null : a, b >= max ? null : b])}
      label={(x) => (x <= min || x >= max ? 'no limit' : format(x))}
      marks={[
        { value: min, label: '−∞' },
        ...(mark === undefined ? [] : [{ value: mark, label: format(mark) }]),
        { value: max, label: '∞' },
      ]}
      thumbFromLabel={`${label}: the low end`}
      thumbToLabel={`${label}: the high end`}
      size={2}
      thumbSize={14}
      color="var(--muted)"
      className="ui-slider"
    />
  );
}
