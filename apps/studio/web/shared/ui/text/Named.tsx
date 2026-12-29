import type { ReactNode } from 'react';
import styles from './Named.module.css';

// The name of a thing in a sentence, as its files have it
export const Named = ({ children }: { children: ReactNode }) => (
  <span className={styles.name}>{children}</span>
);
