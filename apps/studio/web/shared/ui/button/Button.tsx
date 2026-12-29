import { clsx } from 'clsx';
import type { ComponentPropsWithRef } from 'react';
import styles from './Button.module.css';

// A button of words. What its kind says: the main action, one of a screen
// or a dialog (primary, or danger if it cannot be undone), what else can be
// done there (plain), and what is done to a value beside it (small); in a
// bar, bare or framed; in a sheet, a few words at the end of a row (text),
// what adds one more (dashed), and what is said and can be clicked (link).
// Its className is for its room in the place where it is, not for its look.
export function Button({
  kind = 'plain',
  bad,
  type = 'button',
  className,
  ...rest
}: {
  kind?: 'primary' | 'danger' | 'plain' | 'small' | 'bare' | 'framed' | 'text' | 'dashed' | 'link';
  // Whether what it does, or names, is wrong
  bad?: boolean;
} & ComponentPropsWithRef<'button'>) {
  return (
    <button
      {...rest}
      type={type}
      className={clsx(styles.button, className)}
      data-kind={kind}
      data-bad={bad || undefined}
    />
  );
}
