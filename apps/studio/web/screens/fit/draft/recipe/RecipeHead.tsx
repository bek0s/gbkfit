import type { ReactNode } from 'react';
import styles from './RecipeHead.module.css';

// The head of a part of the recipe. It has what the items under it have in common, and the button
// that acts on all of them.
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

// The pieces of the recipe that changed since a run was made of them
export const Changed = ({ since, changed }: { since: string; changed: string[] }) => (
  <p className={styles.changed}>
    Changed since {since}: {changed.join(', ')}
  </p>
);
