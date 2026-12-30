import type { ReactNode } from 'react';
import { useRecipe } from './context';
import styles from './ModelRows.module.css';

// Rows of the data and the model of the recipe. If those are fixed, the boxes take no input and
// look like it.
export function ModelRows({ children }: { children: ReactNode }) {
  const { isFixed } = useRecipe();
  if (!isFixed) return children;
  return (
    <fieldset className={styles.fixed} disabled>
      {children}
    </fieldset>
  );
}
