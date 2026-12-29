// A figure: its title over what it shows, in a column.
import clsx from 'clsx';
import type { ReactNode } from 'react';
import styles from './Figure.module.css';
import { FigureTitle } from './FigureTitle';

export function Figure({
  className,
  width,
  height,
  beside,
  children,
  ...title
}: Omit<Parameters<typeof FigureTitle>[0], 'children'> & {
  className?: string;
  width?: number;
  height?: number | string;
  // What goes after what is said beside the title, e.g. a button
  beside?: ReactNode;
  children: ReactNode;
}) {
  return (
    <figure className={clsx(styles.figure, className)} style={{ width, height }}>
      <FigureTitle {...title}>{beside}</FigureTitle>
      {children}
    </figure>
  );
}

// What a figure of a height shows, as tall as its title leaves it
export function FigureBody({ children }: { children: ReactNode }) {
  return <div className={styles.body}>{children}</div>;
}
