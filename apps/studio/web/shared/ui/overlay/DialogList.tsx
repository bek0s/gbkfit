import type { ReactNode } from 'react';
import styles from './DialogList.module.css';

// A list in a dialog, which scrolls if it is long: names, as their files
// have them, each with a few words at its end, e.g. its size. It is faint if
// it is of what is left out.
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
