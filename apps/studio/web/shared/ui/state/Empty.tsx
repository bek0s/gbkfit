import type { ReactNode } from 'react';
import styles from './Empty.module.css';

// What is said in the middle of a place with nothing to show: why, or what
// it waits for
export function Empty({ title, children }: { title?: string; children?: ReactNode }) {
  return (
    <div className={styles.empty}>
      {title && <b>{title}</b>}
      {children}
    </div>
  );
}
