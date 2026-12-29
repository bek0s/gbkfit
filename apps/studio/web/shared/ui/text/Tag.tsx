import type { ReactNode } from 'react';
import styles from './Tag.module.css';

// What a thing is, in a word or two, in the colour of its kind (tone: a CSS
// colour, e.g. 'var(--role-line)')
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
