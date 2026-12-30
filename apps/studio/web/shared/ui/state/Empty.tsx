import type { ReactNode } from 'react';
import styles from './Empty.module.css';

// A message in the middle of an empty place. It says why there is nothing to show, or what is
// awaited.
export function Empty({ title, children }: { title?: string; children?: ReactNode }) {
  return (
    <div className={styles.empty}>
      {title && <b>{title}</b>}
      {children}
    </div>
  );
}
