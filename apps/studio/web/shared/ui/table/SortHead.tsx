import type { ReactNode } from 'react';
import styles from './SortHead.module.css';
import type { Sort } from './sorting';

// The head of a column, which sorts the table by it (up, or down first:
// e.g. the latest first; a click again: the other way), and says by what
// (e.g. 'the area of the beam')
export function SortHead({
  column,
  sort,
  onSort,
  by,
  downFirst = false,
  numeric,
  children,
}: {
  column: string;
  sort: Sort;
  onSort: (sort: Sort) => void;
  by: string;
  downFirst?: boolean;
  // Its values are numbers, at the right of their cells
  numeric?: boolean;
  children: ReactNode;
}) {
  const active = sort.column === column;
  return (
    <th
      data-numeric={numeric || undefined}
      aria-sort={active ? (sort.down ? 'descending' : 'ascending') : 'none'}
    >
      <button
        type="button"
        className={styles.sort}
        data-active={active || undefined}
        title={`Sort by ${by}`}
        onClick={() => onSort({ column, down: active ? !sort.down : downFirst })}
      >
        {children}
        <span className={styles.sign} aria-hidden>
          {active ? (sort.down ? '↓' : '↑') : ''}
        </span>
      </button>
    </th>
  );
}
