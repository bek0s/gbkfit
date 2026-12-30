import type { ReactNode } from 'react';
import styles from './RowName.module.css';

// The name of a row in the sheet of a dataset, before its value
export const RowName = ({ title, children }: { title?: string; children: ReactNode }) => (
  <span className={styles.name} title={title}>
    {children}
  </span>
);
