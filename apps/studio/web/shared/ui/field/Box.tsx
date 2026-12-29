import { clsx } from 'clsx';
import type { ComponentPropsWithRef, ReactNode } from 'react';
import styles from './Box.module.css';

// The box of a value that is typed, a number or a text, as the rows of the
// sheets and the tools have it. It is invalid if its value is wrong.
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

// A box of a text of several lines, which can be made taller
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

// The box of a choice: what is chosen, faint if that is none, and what opens
// the menu of the choices, its last child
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

// In the place of a box, a value that is only read here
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
