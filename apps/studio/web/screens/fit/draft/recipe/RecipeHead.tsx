import type { ReactNode } from 'react';
import styles from './RecipeHead.module.css';

// The head of a part of the recipe: what its blocks have in common, and what is done
// with them all
export const RecipeHead = ({
  title,
  action,
  children,
}: {
  title: string;
  action?: ReactNode;
  children?: ReactNode;
}) => (
  <div className={styles.head}>
    <h2>{title}</h2>
    {action}
    {children}
  </div>
);

// What changed in the pieces of the recipe since a run was made of them
export const Changed = ({ since, changed }: { since: string; changed: string[] }) => (
  <p className={styles.changed}>
    Changed since {since}: {changed.join(', ')}
  </p>
);
