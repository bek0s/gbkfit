import type { ReactNode } from 'react';
import styles from './SheetBlock.module.css';

// A block of a sheet: rows, or pieces, under a head
export const SheetBlock = ({ id, children }: { id?: string; children: ReactNode }) => (
  <section id={id} className={styles.block}>
    {children}
  </section>
);

// The head of a block: its title, a few words after it, e.g. how many it
// has, and at its end what is done with them all, e.g. what adds one
export const SheetHead = ({
  about,
  note,
  actions,
  children,
}: {
  // The tooltip of the head
  about?: string;
  note?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
}) => (
  <h3 className={styles.head} title={about}>
    {children}
    {note && <span className={styles.note}>{note}</span>}
    {actions && <span className={styles.actions}>{actions}</span>}
  </h3>
);
