import type { ReactNode } from 'react';
import { snap } from '@/shared/lib/values';
import { Slider } from '@/shared/ui/field/Slider';

type Span = [number, number];

// How far an arrow key moves the knob, a fraction of the span
const STEP = 0.01;

// The place of a value on a span, a fraction of it
export function placeIn([low, high]: Span, value: number): number {
  return Math.max(0, Math.min(1, (value - low) / (high - low || 1)));
}

// The value at a fraction of a span, rounded as a drag (see snap)
export function valueIn(span: Span, at: number): number {
  return snap(span[0] + at * (span[1] - span[0]), span);
}

// The slider beside the box of a number, over a span. The Tab goes from box to box, past the
// sliders between them, unless one is a stop of it.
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
