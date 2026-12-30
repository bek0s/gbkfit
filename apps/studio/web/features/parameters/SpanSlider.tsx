import type { ReactNode } from 'react';
import { snap } from '@/shared/lib/values';
import { Slider } from '@/shared/ui/field/Slider';

type Span = [number, number];

// An arrow key moves the knob by this fraction of the span
const STEP = 0.01;

// The place of a value on a span, as a fraction from 0 to 1
export function placeIn([low, high]: Span, value: number): number {
  return Math.max(0, Math.min(1, (value - low) / (high - low || 1)));
}

// The value at a fraction of a span, rounded for a drag (see snap)
export function valueIn(span: Span, at: number): number {
  return snap(span[0] + at * (span[1] - span[0]), span);
}

// A slider over a span, beside the box of a number. The Tab key skips the slider, because the box
// sets the same value, unless `isTabStop` is set.
export const SpanSlider = ({
  span,
  value,
  label,
  isTabStop = false,
  onChange,
  children,
}: {
  span: Span;
  value: number;
  label: string;
  isTabStop?: boolean;
  onChange: (value: number) => void;
  children?: ReactNode;
}) => (
  <Slider
    at={placeIn(span, value)}
    label={label}
    value={value}
    range={span}
    step={STEP}
    isTabStop={isTabStop}
    onAt={(at) => onChange(valueIn(span, at))}
  >
    {children}
  </Slider>
);
