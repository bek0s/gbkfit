import type { ReactNode } from 'react';
import styles from './BarTitle.module.css';

// The name of what a screen shows, in the bar, if the user cannot change the name
export const BarTitle = ({ children }: { children: ReactNode }) => (
  <h1 className={styles.title}>{children}</h1>
);
