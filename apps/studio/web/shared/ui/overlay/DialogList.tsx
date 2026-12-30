import type { ReactNode } from 'react';
import styles from './DialogList.module.css';

// A list of names in a dialog, which scrolls if it is long. Each name has a short note at its end,
// e.g. the size of a file. `faint` is for a list of things that are left out.
export function DialogList({
  label,
  items,
  faint,
}: {
  label: string;
  items: { key: string; name: string; note: ReactNode }[];
  faint?: boolean;
}) {
  return (
    // oxlint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- the keys scroll it
    <ul className={styles.list} aria-label={label} tabIndex={0} data-faint={faint || undefined}>
      {items.map(({ key, name, note }) => (
        <li key={key} className={styles.item}>
          <span className={styles.name}>{name}</span>
          <small className={styles.note}>{note}</small>
        </li>
      ))}
    </ul>
  );
}
