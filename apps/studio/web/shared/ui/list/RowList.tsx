import type { ReactNode } from 'react';
import type { useRowList } from '../hooks/useRowList';
import styles from './RowList.module.css';

const idOf = (name: string) => `row-${name}`;

// A list of rows that is used with the keyboard (see useRowList)
export const RowList = ({
  label,
  rows: { current, listProps },
  children,
}: {
  label: string;
  rows: ReturnType<typeof useRowList>;
  children: ReactNode;
}) => (
  <div
    className={styles.list}
    // oxlint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- the arrow keys walk its rows, which hold controls
    tabIndex={0}
    {...listProps}
    aria-label={label}
    aria-activedescendant={current === null ? undefined : idOf(current)}
  >
    {children}
  </div>
);

// A row of the list. The list finds the row by its name.
export const RowOfList = ({ name, children }: { name: string; children: ReactNode }) => (
  <div id={idOf(name)} data-name={name}>
    {children}
  </div>
);
