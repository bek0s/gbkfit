import { clsx } from 'clsx';
import type { ComponentPropsWithRef, ReactNode } from 'react';
import styles from './Box.module.css';

// The box for a number or a text that the user types. `invalid` marks a wrong value.
export function InputBox({
  kind = 'text',
  invalid,
  className,
  ...rest
}: { kind?: 'number' | 'text'; invalid?: boolean } & ComponentPropsWithRef<'input'>) {
  return (
    <input
      {...rest}
      className={clsx(styles.box, className)}
      data-box={kind}
      data-bad={invalid || undefined}
    />
  );
}

// A box for a text of several lines. The user can make the box taller.
export const TextLines = ({
  invalid,
  ...rest
}: { invalid?: boolean } & Omit<ComponentPropsWithRef<'textarea'>, 'className'>) => (
  <textarea
    {...rest}
    className={clsx(styles.box, styles.lines)}
    data-box="text"
    data-bad={invalid || undefined}
  />
);

// The box that shows the current choice and opens the menu of choices. `faint` is for a box in
// which nothing is chosen. `end` stands at the right, e.g. the arrow of a menu.
export function ChoiceButton({
  faint,
  invalid,
  children,
  end,
  ...rest
}: {
  faint?: boolean;
  invalid?: boolean;
  end: ReactNode;
} & Omit<ComponentPropsWithRef<'button'>, 'className' | 'type'>) {
  return (
    <button
      {...rest}
      type="button"
      className={styles.box}
      data-box="choice"
      data-faint={faint || undefined}
      data-bad={invalid || undefined}
    >
      <span className={styles.chosen}>{children}</span>
      {end}
    </button>
  );
}

// Shows a value that cannot be changed here, in the place of a box
export const ReadBox = ({
  kind = 'text',
  children,
}: {
  kind?: 'number' | 'text';
  children: ReactNode;
}) => (
  <span className={styles.box} data-box={kind} data-read>
    {children}
  </span>
);
