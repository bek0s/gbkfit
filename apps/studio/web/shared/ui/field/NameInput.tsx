import { useState } from 'react';
import styles from './NameInput.module.css';

// The name of a thing in the place of it, as it is typed: set as it is
// entered or left, unless it is empty or that of another (taken). Escape
// leaves it as it was.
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
