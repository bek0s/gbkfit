import type { ReactNode } from 'react';
import styles from './Faint.module.css';

// Words of less weight in a line, e.g. for a value that is not there
export const Faint = ({ title, children }: { title?: string; children: ReactNode }) => (
  <span className={styles.faint} title={title}>
    {children}
  </span>
);
