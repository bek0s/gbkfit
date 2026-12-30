import { useEffect, useRef, useState, type KeyboardEvent, type MouseEvent } from 'react';
import { isShortcut } from './keys';

// A box in which the user can type
const BOX = 'input:not([type="checkbox"], [type="radio"], [type="range"])';

// A list of rows that is used with the keyboard. Each row has its name in the attribute data-name.
// While the list has the focus, Up and Down move to another row, and a digit starts typing in the
// first box of the current row. All other keys go to `onKey`, with the name of the row and a
// function that starts typing in it. Enter and Escape in a box give the focus back to the list. A
// click on a row makes it the current row.
export function useRowList(
  names: readonly string[],
  onKey: (event: KeyboardEvent, name: string, typeIn: () => void) => void,
) {
  const list = useRef<HTMLDivElement>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const current = selected !== null && names.includes(selected) ? selected : null;
  const focus = () => list.current?.focus();
  const rowOf = (name: string) =>
    list.current?.querySelector<HTMLElement>(`[data-name="${CSS.escape(name)}"]`);
  const typeIn = (name: string) => rowOf(name)?.querySelector<HTMLInputElement>(BOX)?.focus();

  useEffect(() => {
    if (current !== null) rowOf(current)?.scrollIntoView({ block: 'nearest' });
  }, [current]);

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const target = event.target as HTMLElement;
    if (target !== list.current) {
      const isLeft = event.key === 'Enter' || event.key === 'Escape';
      if (isLeft && target.matches(BOX)) requestAnimationFrame(focus);
      return;
    }
    if (isShortcut(event)) return;
    const by = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    if (by !== undefined) {
      event.preventDefault();
      const next = current === null ? 0 : names.indexOf(current) + by;
      setSelected(names[Math.max(0, Math.min(names.length - 1, next))] ?? null);
    } else if (current === null) return;
    else if (/^[0-9.-]$/.test(event.key)) typeIn(current);
    else onKey(event, current, () => typeIn(current));
  };

  const onClick = (event: MouseEvent<HTMLDivElement>) => {
    const target = event.target as HTMLElement;
    const row = target.closest<HTMLElement>('[data-name]');
    if (row) setSelected(row.dataset.name!);
    // The row can open something elsewhere on the page, e.g. a menu. A click there is not a click
    // in the list.
    if (list.current?.contains(target) && !target.closest('input, button, textarea')) focus();
  };

  return { current, focus, listProps: { ref: list, onKeyDown, onClick } };
}
