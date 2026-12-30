import type { ReactNode } from 'react';
import styles from './PlainSection.module.css';

// A section of a sheet that cannot be folded: rows or parts under a head
export const PlainSection = ({ id, children }: { id?: string; children: ReactNode }) => (
  <section id={id} className={styles.section}>
    {children}
  </section>
);

// The head of a section: the title, a note after it, e.g. the number of parts, and at the end the
// actions for the whole section, e.g. a button that adds a part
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
