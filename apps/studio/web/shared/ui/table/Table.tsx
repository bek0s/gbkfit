// A table of things of one kind, e.g. of the datasets of a project. The text in a cell stays on one
// line, and a long text is cut (see Cut). A table that is too wide for its place scrolls.
import clsx from 'clsx';
import { useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import styles from './Table.module.css';

export const Table = ({ className, children }: { className?: string; children: ReactNode }) => (
  <table className={clsx(styles.table, className)}>{children}</table>
);

// A table that scrolls by itself. The heads of the columns stay at the top, the first column at the
// left and the last column, with the actions, at the right. A line or a shadow shows that there is
// more to scroll to.
export function ScrolledTable({ children }: { children: ReactNode }) {
  const place = useRef<HTMLDivElement>(null);
  const [hidden, setHidden] = useState({ before: false, after: false });
  useLayoutEffect(() => {
    const element = place.current!;
    const look = () => {
      const before = element.scrollLeft > 0;
      const after = element.scrollLeft + element.clientWidth < element.scrollWidth - 1;
      setHidden((was) => (was.before === before && was.after === after ? was : { before, after }));
    };
    const observer = new ResizeObserver(look);
    observer.observe(element);
    observer.observe(element.firstElementChild!);
    element.addEventListener('scroll', look, { passive: true });
    return () => {
      observer.disconnect();
      element.removeEventListener('scroll', look);
    };
  }, []);
  return (
    <div
      ref={place}
      className={styles.place}
      data-before={hidden.before || undefined}
      data-after={hidden.after || undefined}
    >
      <Table>{children}</Table>
    </div>
  );
}

// A cell with a number, which stands at the right
export const NumberCell = ({ title, children }: { title?: string; children: ReactNode }) => (
  <td data-numeric title={title}>
    {children}
  </td>
);

// The heading of a table, for a place where nothing else says what the table lists
export function TableHeading({
  title,
  count,
  className,
}: {
  title: string;
  count: number;
  className?: string;
}) {
  return (
    <div className={clsx(styles.heading, className)}>
      <h2>{title}</h2>
      <span>{count}</span>
    </div>
  );
}
