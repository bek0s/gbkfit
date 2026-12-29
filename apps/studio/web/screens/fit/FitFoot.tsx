import type { ReactNode } from 'react';
import styles from './FitFoot.module.css';

// The foot of the sheet of a fit: how it is, in two lines, and what is done
// with it
export const FitFoot = ({ lines, children }: { lines: ReactNode; children: ReactNode }) => (
  <>
    <div className={styles.state}>{lines}</div>
    <span className={styles.end}>{children}</span>
  </>
);
