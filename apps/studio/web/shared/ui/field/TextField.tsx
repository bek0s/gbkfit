import { TextInput } from '@mantine/core';
import type { ReactNode } from 'react';
import styles from './TextField.module.css';

// The field of a dialog that asks for a text, e.g. a name. The field takes the focus when the
// dialog opens. A label that is a plain text is only for screen readers, because the title of the
// dialog already says it. Any other label is shown.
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
