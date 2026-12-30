import type { ReactNode } from 'react';
import styles from './ViewNote.module.css';

// Says in the middle of an empty picture that there is nothing to show
export const ViewNote = ({ title, children }: { title?: string; children: ReactNode }) => (
  <p className={styles.note} title={title}>
    {children}
  </p>
);
