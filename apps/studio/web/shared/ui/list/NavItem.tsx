import { NavLink } from '@mantine/core';
import type { ReactNode } from 'react';
import styles from './NavItem.module.css';

// A row of a list to go somewhere by, or to choose from: its label (mono:
// a name, whole or cut, as its files have it), a note at its end, and
// whether it is the one shown.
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
