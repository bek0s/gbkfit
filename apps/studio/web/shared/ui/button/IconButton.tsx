import { clsx } from 'clsx';
import type { ComponentPropsWithRef } from 'react';
import styles from './IconButton.module.css';

// A button with an icon or a sign, given as its children. The size says where the button is: in a
// bar of tools, in a row of a sheet, or beside a text. The label is the name for screen readers,
// and also the tooltip unless there is a longer title. `pressed` says whether the thing that the
// button switches is on, and `bad` whether its action has failed.
export function IconButton({
  label,
  title = label,
  pressed,
  bad,
  size = 'tool',
  className,
  ...rest
}: {
  label: string;
  pressed?: boolean;
  bad?: boolean;
  size?: 'tool' | 'row' | 'small';
} & Omit<ComponentPropsWithRef<'button'>, 'aria-label' | 'aria-pressed' | 'type'>) {
  return (
    <button
      // A menu that opens from the button gives it a name of its own
      aria-label={label}
      {...rest}
      type="button"
      className={clsx(styles.button, className)}
      title={title}
      aria-pressed={pressed}
      data-size={size}
      data-bad={bad || undefined}
    />
  );
}
