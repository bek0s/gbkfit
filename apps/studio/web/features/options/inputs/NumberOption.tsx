import { withinBounds } from '@/entities/library/schema';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { useOptionsScope } from '../context';
import type { InputProps } from '../option';

// A number, in a box that says what it is while it is not given
export function NumberOption({
  option: { title, fallback, isRequired, unset, source },
  reading: { takes },
  value,
  onChange,
}: InputProps<'number'>) {
  const { emptyNumber = 'none' } = useOptionsScope();
  const byDefault = typeof fallback === 'number' ? String(fallback) : null;
  const number: unknown = Array.isArray(value) ? value[0] : value;
  return (
    <NumberInput
      value={typeof number === 'number' ? number : undefined}
      label={title}
      placeholder={source ?? byDefault ?? (isRequired ? 'required' : unset ? 'auto' : emptyNumber)}
      valid={(typed) => withinBounds(typed, takes)}
      wide={source !== undefined}
      onChange={(next) => onChange(next === fallback ? undefined : next)}
      onClear={() => onChange(undefined)}
    />
  );
}
