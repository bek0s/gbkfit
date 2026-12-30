import type { ReactNode } from 'react';
import styles from './Named.module.css';

// The name of a piece or a file within a sentence
export const Named = ({ children }: { children: ReactNode }) => (
  <span className={styles.name}>{children}</span>
);
