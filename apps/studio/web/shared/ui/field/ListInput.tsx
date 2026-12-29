import { useState } from 'react';
import { significant } from '@/shared/lib/format';
import { InputBox } from './Box';

// A list of numbers as typed, e.g. '2 × 2 × 1': a click selects it, to type
// another over it. It is set as it is typed, once each of its numbers is
// valid. `none` is what no numbers read as.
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
  return (
    <InputBox
      aria-label={label}
      value={typing ?? listText(value)}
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

// A list of numbers as written, apart by commas (one: the number)
function listText(value: unknown): string {
  const show = (v: unknown) => (typeof v === 'number' ? significant(v, 6) : '?');
  if (Array.isArray(value)) return value.map(show).join(', ');
  return value === undefined || value === null ? '' : show(value);
}
