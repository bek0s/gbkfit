import { withinBounds } from '@/entities/library/schema';
import { ListInput } from '@/shared/ui/field/ListInput';
import { useOptionsScope } from '../context';
import type { InputProps } from '../option';

// Any number of numbers, typed as a list
export function NumbersInput({
  option: { title, source },
  reading: { takes },
  value,
  onChange,
}: InputProps<'numbers'>) {
  const { emptyNumber } = useOptionsScope();
  return (
    <ListInput
      value={value}
      label={title}
      none={source ?? emptyNumber}
      valid={(typed) => withinBounds(typed, takes)}
      onChange={onChange}
    />
  );
}
