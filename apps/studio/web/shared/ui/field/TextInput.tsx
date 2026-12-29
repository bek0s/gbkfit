import { clsx } from 'clsx';
import { useState } from 'react';
import { flushSync } from 'react-dom';
import { InputBox } from './Box';
import styles from './TextInput.module.css';

// A text of a row, set as it is left or entered; Escape leaves it as it was.
// Narrow, it is for a word beside a value, e.g. its unit.
export function TextInput({
  value,
  label,
  placeholder,
  narrow,
  onChange,
}: {
  value: string;
  label: string;
  placeholder: string;
  narrow?: boolean;
  onChange: (text: string) => void;
}) {
  const [typing, setTyping] = useState<string | null>(null);
  return (
    <InputBox
      className={clsx(narrow && styles.narrow)}
      aria-label={label}
      value={typing ?? value}
      placeholder={placeholder}
      spellCheck={false}
      onChange={(event) => setTyping(event.target.value)}
      onBlur={() => {
        if (typing !== null && typing.trim() !== value) onChange(typing.trim());
        setTyping(null);
      }}
      onKeyDown={(event) => {
        if (event.key === 'Escape') flushSync(() => setTyping(null));
        if (event.key === 'Enter' || event.key === 'Escape') event.currentTarget.blur();
      }}
    />
  );
}
