import { TextInput } from '@mantine/core';
import type { ReactNode } from 'react';
import styles from './TextField.module.css';

// The field of a dialog that asks for a text (e.g. a name), which has the
// focus as the dialog opens. Its label is for readers of screens if it is a
// text, the title of the dialog being over it, and is seen if it is more.
export function TextField({
  value,
  label,
  placeholder,
  onChange,
}: {
  value: string;
  label: ReactNode;
  placeholder?: string;
  onChange: (value: string) => void;
}) {
  const isWords = typeof label === 'string';
  return (
    <TextInput
      size="xs"
      classNames={{ label: styles.label, input: styles.input }}
      value={value}
      placeholder={placeholder}
      label={isWords ? undefined : label}
      aria-label={isWords ? label : undefined}
      autoFocus
      data-autofocus
      onChange={(event) => onChange(event.currentTarget.value)}
    />
  );
}
