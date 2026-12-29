import clsx from 'clsx';
import { useState, type ComponentProps, type FocusEvent, type KeyboardEvent } from 'react';
import styles from './OpenRow.module.css';

// How the keyboard reaches a row (see useRowFocus)
export interface RowFocus {
  tabIndex: number;
  onFocus: (event: FocusEvent<HTMLTableRowElement>) => void;
}

// The rows of a table as the keyboard reaches them: one stop of Tab, the
// row it was last at (else the first), and the arrows from row to row. Of
// the key of each row, what makes it that stop.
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

// A row that opens what it is of, by a click or by Enter (null: not now,
// e.g. as it is renamed). The arrows go to the row above or below, from it
// or from what it holds; but keys typed in a field of it, e.g. a name, and
// those of what it opens over the page, e.g. a menu, are theirs.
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
