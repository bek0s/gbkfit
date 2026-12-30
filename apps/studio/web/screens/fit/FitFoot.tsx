import type { ReactNode } from 'react';
import styles from './FitFoot.module.css';

// The foot of the sheet of a fit: two lines on the state of the run, and its buttons
export const FitFoot = ({ lines, children }: { lines: ReactNode; children: ReactNode }) => (
  <>
    <div className={styles.state}>{lines}</div>
    <span className={styles.end}>{children}</span>
  </>
);
