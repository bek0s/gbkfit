import { TextInput } from '@/shared/ui/field/TextInput';
import type { InputProps } from '../option';

export const TextOption = ({
  option: { title, fallback },
  value,
  onChange,
}: Omit<InputProps<'text'>, 'reading'>) => (
  <TextInput
    value={typeof value === 'string' ? value : ''}
    label={title}
    placeholder={typeof fallback === 'string' ? fallback : 'none'}
    onChange={(text) => onChange(text === '' ? undefined : text)}
  />
);
