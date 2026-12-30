import type { ReactNode } from 'react';
import styles from './Tag.module.css';

// One or two words that say what something is, in the colour of its kind. `tone` is a CSS colour,
// e.g. 'var(--role-line)'.
export function Tag({
  tone,
  title,
  children,
}: {
  tone: string;
  title?: string;
  children: ReactNode;
}) {
  return (
    <span className={styles.tag} style={{ color: tone }} title={title}>
      {children}
    </span>
  );
}
