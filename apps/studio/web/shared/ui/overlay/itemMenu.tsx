// The menu of an item in a list, e.g. of a row of a table or of a run. It opens from a button that
// is seen while the pointer is on the item, or at the place where the user right-clicks the item.
// With the menu key it opens under the button.
import { useRef, useState, type MouseEvent, type RefObject } from 'react';
import { Menu, PointMenu } from './Menu';
import type { MenuEntry } from './entries';
import { IconButton } from '../button/IconButton';
import { MoreIcon } from '../icons/icons';
import styles from './itemMenu.module.css';

// The menu of an item, and the handler for a right click on the item. `label` is the name of the
// menu, `title` the tooltip of its button, and `item` the element that gets the focus back when the
// menu closes.
export function useItemMenu({
  label,
  title,
  entries,
  item,
}: {
  label: string;
  title: string;
  entries: MenuEntry[];
  item: RefObject<HTMLElement | null>;
}) {
  // The place of the right click, relative to the box of the menu
  const [pointed, setPointed] = useState<[number, number] | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const onContextMenu = (event: MouseEvent) => {
    const from = box.current?.getBoundingClientRect();
    const under = button.current?.getBoundingClientRect();
    if (!from || !under) return;
    event.preventDefault();
    // A right click opens the menu at the pointer. The menu key opens it under the button.
    setPointed(
      event.button === 2
        ? [event.clientX - from.left, event.clientY - from.top]
        : [under.left - from.left, under.bottom - from.top],
    );
  };
  const menu = (
    // A right click on the menu must not count as one on the item
    <div ref={box} className={styles.menu} onContextMenu={(event) => event.stopPropagation()}>
      <Menu
        label={label}
        side="end"
        returnFocus={false}
        entries={entries}
        target={
          // The Tab key skips the button, because the menu key opens the menu too
          <IconButton ref={button} label={label} title={title} tabIndex={-1}>
            <MoreIcon />
          </IconButton>
        }
      />
      {pointed && (
        <PointMenu
          at={pointed}
          entries={entries}
          label={label}
          onClose={() => {
            setPointed(null);
            item.current?.focus({ preventScroll: true });
          }}
        />
      )}
    </div>
  );
  return { menu, onContextMenu };
}
