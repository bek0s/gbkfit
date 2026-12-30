import { withinBounds } from '@/entities/library/schema';
import { ListInput } from '@/shared/ui/field/ListInput';
import { useOptionsScope } from '../context';
import type { InputProps } from '../option';

// The input of a list of numbers, which the user types in one field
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
