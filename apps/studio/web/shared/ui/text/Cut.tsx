import clsx from 'clsx';
import { useState, type ReactNode } from 'react';
import styles from './Cut.module.css';

// Text cut at its end to a width (characters of its font) with '…', and
// never wrapped, e.g. a name in a cell of a table; all of it is on hover
// once it is cut. What it shows is its title, or else what it holds (e.g.
// parts of it in other colours).
export function Cut({
  max,
  title,
  className,
  children,
}: {
  max: number;
  title: string;
  className?: string;
  children?: ReactNode;
}) {
  const [cut, setCut] = useState(false);
  return (
    <span
      className={clsx(styles.cut, className)}
      style={{ maxWidth: `${max}ch` }}
      title={cut ? title : undefined}
      onMouseEnter={(event) =>
        setCut(event.currentTarget.scrollWidth > event.currentTarget.clientWidth)
      }
    >
      {children ?? title}
    </span>
  );
}
