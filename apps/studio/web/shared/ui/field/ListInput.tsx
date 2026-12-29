import { useState } from 'react';
import { significant } from '@/shared/lib/format';
import { InputBox } from './Box';
import { savedText } from './saved';

// A list of numbers as typed, e.g. '2 × 2 × 1': a click selects it, to type
// another over it. It is set as it is typed, once each of its numbers is
// valid. `none` is what no numbers read as. What of it is no number shows as it is saved,
// marked.
export function ListInput({
  value,
  label,
  none = 'none',
  valid,
  onChange,
}: {
  value: unknown;
  label: string;
  none?: string;
  valid: (value: number) => boolean;
  onChange: (value: unknown) => void;
}) {
  const [typing, setTyping] = useState<string | null>(null);
  // One alone, or several; none given, none
  const items: unknown[] = [value ?? []].flat();
  return (
    <InputBox
      aria-label={label}
      value={typing ?? items.map(itemText).join(', ')}
      invalid={typing === null && items.some((item) => typeof item !== 'number')}
      placeholder={none}
      onFocus={(event) => event.currentTarget.select()}
      onChange={(event) => {
        setTyping(event.target.value);
        const text = event.target.value.trim();
        if (text === '') return onChange(undefined);
        const parts = text
          .split(/\s*(?:[×x*,]|\s)\s*/i)
          .filter(Boolean)
          .map(Number);
        if (parts.length === 0 || !parts.every(valid)) return;
        onChange(parts);
      }}
      onBlur={() => setTyping(null)}
      onKeyDown={(event) => event.key === 'Enter' && event.currentTarget.blur()}
    />
  );
}

const itemText = (item: unknown) =>
  typeof item === 'number' ? significant(item, 6) : savedText(item);
