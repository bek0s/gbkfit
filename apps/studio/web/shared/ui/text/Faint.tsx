import type { ReactNode } from 'react';
import styles from './Faint.module.css';

// Words in a quiet colour, e.g. in place of a missing value
export const Faint = ({ title, children }: { title?: string; children: ReactNode }) => (
  <span className={styles.faint} title={title}>
    {children}
  </span>
);
