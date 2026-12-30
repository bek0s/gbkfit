import { CloseButton } from '@mantine/core';
import type { ReactNode } from 'react';
import styles from './Chip.module.css';

// The name of one of several things in a line, with a button that removes the thing
export function Chip({
  title,
  removeLabel,
  onRemove,
  children,
}: {
  title?: string;
  removeLabel: string;
  onRemove: () => void;
  children: ReactNode;
}) {
  return (
    <span className={styles.chip} title={title}>
      <span className={styles.text}>{children}</span>
      <CloseButton
        size="xs"
        className={styles.remove}
        title={removeLabel}
        aria-label={removeLabel}
        onClick={onRemove}
      />
    </span>
  );
}
