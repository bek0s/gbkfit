import { NavLink } from '@mantine/core';
import type { ReactNode } from 'react';
import styles from './NavItem.module.css';

// A row of a list from which the user goes somewhere or chooses something. `note` stands at the end
// of the row, and `active` marks the shown item. With `mono` the label is written as in a file, for
// a name.
export function NavItem({
  label,
  note,
  active,
  mono,
  onClick,
}: {
  label: string;
  note?: ReactNode;
  active?: boolean;
  mono?: boolean;
  onClick: () => void;
}) {
  return (
    <NavLink
      component="button"
      variant="light"
      classNames={{ root: styles.item, label: styles.label }}
      label={label}
      rightSection={note !== undefined && <small className={styles.note}>{note}</small>}
      active={active}
      aria-current={active ? 'true' : undefined}
      data-mono={mono || undefined}
      onClick={onClick}
    />
  );
}
