import clsx from 'clsx';
import type { ReactNode } from 'react';
import styles from './Note.module.css';

interface NoteProps {
  // In a line, e.g. as the control of a row
  inline?: boolean;
  className?: string;
  title?: string;
  children: ReactNode;
}

// What is said in the place of what is not there, or not yet (small: in a
// sheet, under the heads of its pieces)
export function Note({
  inline,
  small,
  className,
  title,
  children,
}: NoteProps & { small?: boolean }) {
  const Element = inline ? 'span' : 'p';
  return (
    <Element
      className={clsx(styles.note, className)}
      title={title}
      data-part="note"
      data-small={small || undefined}
    >
      {children}
    </Element>
  );
}

// Why something failed
export function Failure({ inline, className, title, children }: NoteProps) {
  const Element = inline ? 'span' : 'p';
  return (
    <Element className={clsx(styles.failure, className)} title={title} data-part="note">
      {children}
    </Element>
  );
}
