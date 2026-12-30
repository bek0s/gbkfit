import clsx from 'clsx';
import { useState, type ComponentProps, type FocusEvent, type KeyboardEvent } from 'react';
import styles from './OpenRow.module.css';

// The properties that let the keyboard reach a row (see useRowFocus)
export interface RowFocus {
  tabIndex: number;
  onFocus: (event: FocusEvent<HTMLTableRowElement>) => void;
}

// Lets the keyboard move through the rows of a table. The Tab key stops only at one row, the one
// that had the focus last or else the first. The arrow keys go from row to row. The result gives
// the properties of a row by its key.
export function useRowFocus(keys: readonly string[]): (key: string) => RowFocus {
  const [at, setAt] = useState<string | null>(null);
  const current = at !== null && keys.includes(at) ? at : keys[0];
  return (key) => ({
    tabIndex: key === current ? 0 : -1,
    onFocus: (event) => {
      if (event.target === event.currentTarget) setAt(key);
    },
  });
}

// A row of a table that opens something on a click or with Enter. `onOpen` is null while the row
// cannot be opened, e.g. while it is renamed. The arrow keys go to the row above or below. Keys in
// a field of the row, or in a menu that the row has opened, do not count.
export function OpenRow({
  focus,
  onOpen,
  className,
  ...row
}: { focus: RowFocus; onOpen: (() => void) | null } & Omit<
  ComponentProps<'tr'>,
  'onClick' | 'onKeyDown' | 'onFocus' | 'tabIndex'
>) {
  const onKeyDown = (event: KeyboardEvent<HTMLTableRowElement>) => {
    const at = event.currentTarget;
    const target = event.target as HTMLElement;
    if (!at.contains(target) || target.closest('input, textarea, select')) return;
    if (event.key === 'Enter' && target === at) onOpen?.();
    const to = { ArrowDown: at.nextElementSibling, ArrowUp: at.previousElementSibling }[event.key];
    if (to instanceof HTMLElement) {
      event.preventDefault();
      to.focus();
    }
  };
  return (
    <tr
      {...row}
      {...focus}
      className={clsx(styles.row, className)}
      onClick={onOpen ?? undefined}
      onKeyDown={onKeyDown}
    />
  );
}
