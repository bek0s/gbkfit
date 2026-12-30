import clsx from 'clsx';
import type { ReactNode } from 'react';
import styles from './Note.module.css';

interface NoteProps {
  // Whether the note is within a line, e.g. in place of the control of a row
  inline?: boolean;
  className?: string;
  title?: string;
  children: ReactNode;
}

// A message in place of something that is missing or not there yet. The small size is for the
// sections of a sheet.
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

// The message of a failure
export function Failure({ inline, className, title, children }: NoteProps) {
  const Element = inline ? 'span' : 'p';
  return (
    <Element className={clsx(styles.failure, className)} title={title} data-part="note">
      {children}
    </Element>
  );
}
