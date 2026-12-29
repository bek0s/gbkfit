import clsx from 'clsx';
import type { ReactNode } from 'react';
import styles from './Note.module.css';

interface NoteProps {
  // In a line, e.g. as the control of a row
  inline?: boolean;
  className?: string;
  children: ReactNode;
}

// What is said in the place of what is not there, or not yet (small: in a
// sheet, under the heads of its blocks)
export function Note({ inline, small, className, children }: NoteProps & { small?: boolean }) {
  const Element = inline ? 'span' : 'p';
  return (
    <Element
      className={clsx(styles.note, className)}
      data-part="note"
      data-small={small || undefined}
    >
      {children}
    </Element>
  );
}

// Why something failed
export function Failure({ inline, className, children }: NoteProps) {
  const Element = inline ? 'span' : 'p';
  return (
    <Element className={clsx(styles.failure, className)} data-part="note">
      {children}
    </Element>
  );
}
