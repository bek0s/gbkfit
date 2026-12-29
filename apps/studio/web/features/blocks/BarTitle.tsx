import type { ReactNode } from 'react';
import styles from './BarTitle.module.css';

// The name in the bar of what a screen shows, where it is not one to change
export const BarTitle = ({ children }: { children: ReactNode }) => (
  <h1 className={styles.title}>{children}</h1>
);
