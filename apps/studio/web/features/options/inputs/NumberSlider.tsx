import { Slider } from '@/shared/ui/field/Slider';
import type { SliderSpan } from '../sliders';

// The slider of a number. A logarithmic slider moves along the logarithm of the value, and rounds
// the value to 3 significant digits. The knob is at the start if there is no value, and at an end
// if the value is outside the span.
export function NumberSlider({
  span: { min, max, step, isLog = false },
  label,
  value,
  onChange,
}: {
  span: SliderSpan;
  label: string;
  value: number | undefined;
  onChange: (value: number) => void;
}) {
  const [first, last] = isLog ? [Math.log10(min), Math.log10(max)] : [min, max];
  const along = (number: number) => (isLog ? Math.log10(Math.max(number, min)) : number);
  const at = value === undefined ? 0 : (along(value) - first) / (last - first);
  const set = (fraction: number) => {
    const x = first + Math.round((fraction * (last - first)) / step) * step;
    onChange(Number((isLog ? 10 ** x : Math.min(max, x)).toPrecision(isLog ? 3 : 6)));
  };
  return (
    <Slider
      label={label}
      value={value}
      range={[min, max]}
      at={Math.min(1, Math.max(0, at))}
      step={step / (last - first)}
      onAt={set}
    />
  );
}
