import { rangeOfNumber, withinBounds } from '@/entities/library/schema';
import { rangeText } from '@/shared/lib/values';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { useOptionsScope } from '../context';
import type { InputProps } from '../option';
import type { SliderSpan } from '../sliders';
import { NumberSlider } from './NumberSlider';

// The box of a number, with a slider if `slider` is given. An empty box says what the library uses
// if the option is not given.
export function NumberOption({
  option: { title, fallback, isRequired, unset, source },
  reading: { takes },
  value,
  onChange,
  slider,
}: InputProps<'number'> & { slider?: SliderSpan | null }) {
  const { emptyNumber = 'none' } = useOptionsScope();
  const byDefault = typeof fallback === 'number' ? fallback : undefined;
  const given: unknown = Array.isArray(value) ? value[0] : value;
  const number = typeof given === 'number' ? given : undefined;
  const set = (next: number) => onChange(next === byDefault ? undefined : next);
  return (
    <>
      <NumberInput
        value={given}
        label={title}
        placeholder={
          source ??
          byDefault?.toString() ??
          (isRequired ? 'required' : unset ? 'auto' : emptyNumber)
        }
        valid={(typed) => withinBounds(typed, takes)}
        allowed={rangeText(rangeOfNumber(takes[0]))}
        wide={source !== undefined}
        onChange={set}
        onClear={() => onChange(undefined)}
      />
      {slider && (
        <NumberSlider span={slider} label={title} value={number ?? byDefault} onChange={set} />
      )}
    </>
  );
}
