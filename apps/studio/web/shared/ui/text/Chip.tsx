import { CloseButton } from '@mantine/core';
import type { ReactNode } from 'react';
import styles from './Chip.module.css';

// What names one of a few things in a row, with a button that takes it away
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
