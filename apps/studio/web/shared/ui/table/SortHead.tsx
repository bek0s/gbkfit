import type { ReactNode } from 'react';
import styles from './SortHead.module.css';
import type { Sort } from './sorting';

// The head of a column that sorts the table when it is clicked. Another click turns the order
// around. With `downFirst` the first click puts the highest value at the top, e.g. for times. `by`
// says in the tooltip what the column sorts by, e.g. 'the area of the beam'.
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
  // Whether the values are numbers, which stand at the right of their cells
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
