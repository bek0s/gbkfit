import type { ReactNode } from 'react';
import styles from './PlainSection.module.css';

// A section of a sheet that does not fold: rows, or parts, under a head
export const PlainSection = ({ id, children }: { id?: string; children: ReactNode }) => (
  <section id={id} className={styles.section}>
    {children}
  </section>
);

// The head of a section: its title, a few words after it, e.g. how many it
// has, and at its end what is done with them all, e.g. what adds one
export const SectionHead = ({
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
