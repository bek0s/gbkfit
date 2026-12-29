import type { ReactNode } from 'react';
import styles from './RowName.module.css';

// What a row of the sheet of a dataset is, before its value
export const RowName = ({ title, children }: { title?: string; children: ReactNode }) => (
  <span className={styles.name} title={title}>
    {children}
  </span>
);
