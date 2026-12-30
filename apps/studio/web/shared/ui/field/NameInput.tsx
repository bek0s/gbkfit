import { useState } from 'react';
import styles from './NameInput.module.css';

// A field to change the name of something, shown in the place of the name. The new name is set when
// the user presses Enter or leaves the field, unless the name is empty or among `taken`. Escape
// keeps the old name.
export function NameInput({
  value,
  taken = [],
  onCommit,
  onCancel,
}: {
  value: string;
  taken?: string[];
  onCommit: (name: string) => void;
  onCancel: () => void;
}) {
  const [text, setText] = useState<string | null>(null);
  const name = (text ?? value).trim();
  const isTaken = name !== value && taken.includes(name);
  const commit = () => {
    if (name && name !== value && !isTaken) onCommit(name);
    else onCancel();
    setText(null);
  };
  return (
    <input
      className={styles.name}
      value={text ?? value}
      placeholder="name"
      autoFocus
      onChange={(event) => setText(event.currentTarget.value)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === 'Enter' && !isTaken) event.currentTarget.blur();
        if (event.key === 'Escape') {
          setText(null);
          onCancel();
        }
      }}
      aria-label="Its name"
      aria-invalid={isTaken || undefined}
      title={isTaken ? `${name} is the name of another` : undefined}
      spellCheck={false}
    />
  );
}
