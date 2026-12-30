// A figure with its title.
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
  // Shown after the remark beside the title, e.g. a button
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

// The content of a figure with a fixed height. It takes the height that the title leaves.
export function FigureBody({ children }: { children: ReactNode }) {
  return <div className={styles.body}>{children}</div>;
}
