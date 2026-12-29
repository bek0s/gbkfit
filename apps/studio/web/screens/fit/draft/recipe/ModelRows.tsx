import type { ReactNode } from 'react';
import { useRecipe } from './context';
import styles from './ModelRows.module.css';

// Rows of the data and the model of the recipe: only read while it is fixed, when
// their boxes take nothing, and look so
export function ModelRows({ children }: { children: ReactNode }) {
  const { isFixed } = useRecipe();
  if (!isFixed) return children;
  return (
    <fieldset className={styles.fixed} disabled>
      {children}
    </fieldset>
  );
}
