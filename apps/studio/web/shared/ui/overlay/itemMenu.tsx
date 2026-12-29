// The menu of an item of a list (e.g. a row of a table, a run of a fit): of
// its button, shown as the pointer is on the item, or where the item is
// right-clicked (or, of the menu key, under the button).
import { useRef, useState, type MouseEvent, type RefObject } from 'react';
import { MoreIcon } from '../icons/icons';
import { DropMenu, PointMenu, type MenuEntry } from './overlays';

// The menu (label: its name; title: what the tooltip of its button says it
// does; item: what has the focus again once it closes), and what its item
// does as it is right-clicked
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
  // (where it was right-clicked, in the box of the menu)
  const [pointed, setPointed] = useState<[number, number] | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const onContextMenu = (event: MouseEvent) => {
    const from = box.current?.getBoundingClientRect();
    const under = button.current?.getBoundingClientRect();
    if (!from || !under) return;
    event.preventDefault();
    // (of the right button, where it was pressed; of the keyboard, under
    // the button of the menu)
    setPointed(
      event.button === 2
        ? [event.clientX - from.left, event.clientY - from.top]
        : [under.left - from.left, under.bottom - from.top],
    );
  };
  const menu = (
    // (a right click on the menu itself is not one on its item)
    <div ref={box} className="ui-item-menu" onContextMenu={(event) => event.stopPropagation()}>
      <DropMenu
        label={label}
        at="end"
        returnFocus={false}
        entries={entries}
        target={
          // (not a stop of Tab: the menu key of the item opens it)
          <button
            ref={button}
            type="button"
            className="ui-item-menu-button"
            tabIndex={-1}
            title={title}
            aria-label={label}
          >
            <MoreIcon />
          </button>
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
