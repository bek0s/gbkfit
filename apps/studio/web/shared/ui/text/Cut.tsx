import clsx from 'clsx';
import { useState, type ReactNode } from 'react';
import styles from './Cut.module.css';

// A text on one line that is cut with '…' if it is longer than `max` characters. `title` is the
// full text, which is the tooltip of a cut text. The children can show it in another way, e.g. with
// parts in other colours.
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
