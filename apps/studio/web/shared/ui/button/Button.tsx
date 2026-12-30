import { clsx } from 'clsx';
import type { ComponentPropsWithRef } from 'react';
import styles from './Button.module.css';

// A button with words. The kind says what the button is for:
// - primary: the main action of a screen or a dialog
// - danger: a main action that cannot be undone
// - plain: any other action of a screen or a dialog
// - small: an action on the value beside it
// - bare, framed: an action in a bar, without or with a border
// - text: a few words at the end of a row of a sheet
// - dashed: adds one more item to a list
// - link: words in a text that can be clicked
//
// Use `className` only to place the button, not to change its look.
export function Button({
  kind = 'plain',
  bad,
  type = 'button',
  className,
  ...rest
}: {
  kind?: 'primary' | 'danger' | 'plain' | 'small' | 'bare' | 'framed' | 'text' | 'dashed' | 'link';
  // Whether the action, or the thing that the button names, has an error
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
