import { clsx } from 'clsx';
import type { ComponentPropsWithRef } from 'react';
import styles from './IconButton.module.css';

// A button of an icon or a sign, its children: of a bar of tools, of a row
// of a sheet, or a small one beside a text. Its label is its name for
// readers of screens, and its tooltip, unless that says more. It is pressed
// while what it turns on is on, and bad if what it does failed.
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
      // The menu that opens from it names it by itself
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
