import type { ReactNode } from 'react';
import type { useRowList } from '../hooks/useRowList';
import styles from './RowList.module.css';

const idOf = (name: string) => `row-${name}`;

// The rows that the keys walk while the list has the focus (see useRowList)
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

// What is of a row of the list, found by the name of the row
export const RowOfList = ({ name, children }: { name: string; children: ReactNode }) => (
  <div id={idOf(name)} data-name={name}>
    {children}
  </div>
);
