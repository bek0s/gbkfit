import { useEffect, useRef, useState, type KeyboardEvent, type MouseEvent } from 'react';
import { isShortcut } from './keys';

// A box that is typed in
const BOX = 'input:not([type="checkbox"], [type="radio"], [type="range"])';

// A list of rows, each marked with data-name, that the keys walk while it
// has the focus: Up and Down move to another row, a digit starts typing in
// the first box of the row, and any other key is the caller's, given the
// row and what starts typing in it. Enter and Escape in a box give the keys back to the list, and a click
// on a row makes it the current one.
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
    // What a row opens elsewhere on the page, e.g. a menu, is not in the list
    if (list.current?.contains(target) && !target.closest('input, button, textarea')) focus();
  };

  return { current, focus, listProps: { ref: list, onKeyDown, onClick } };
}
