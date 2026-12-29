// A table of what is alike, e.g. the datasets of a project. Its cells are
// never wrapped: a long text is cut (see Cut), and a table too wide for its
// place scrolls.
import clsx from 'clsx';
import { useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import styles from './Table.module.css';

export const Table = ({ className, children }: { className?: string; children: ReactNode }) => (
  <table className={clsx(styles.table, className)}>{children}</table>
);

// A table in a place of its own. As it scrolls, the heads of its columns
// stay at the top, its first column (what each row is) at the left and its
// last (what is done with a row) at the right: a line, or a shade, says
// that there is more under them.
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

// A cell of a number, at its right
export const NumberCell = ({ title, children }: { title?: string; children: ReactNode }) => (
  <td data-numeric title={title}>
    {children}
  </td>
);

// The heading of a table, if what is over it does not say what it lists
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
