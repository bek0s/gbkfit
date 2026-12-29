import { Menu as MantineMenu } from '@mantine/core';
import type { KeyboardEvent, ReactElement, ReactNode } from 'react';
import { ItemRemoveButton } from '../button/RemoveButton';
import { Description } from './Description';
import type { MenuAction, MenuEntry } from './entries';
import styles from './Menu.module.css';
import { fittedTo } from './placement';
import { SearchMenu } from './SearchMenu';

// The most actions of a menu without a field that finds them
const SEARCHED = 10;

const fitted = fittedTo(Infinity);
const CLASSES = {
  dropdown: styles.menu,
  item: styles.item,
  label: styles.label,
  divider: styles.line,
};

// A menu of what can be done, which drops from a button (its target): from
// the left of it, or, of one at the end of its line, from its right. The
// arrow keys move along its items. One of many items is searched, or any if
// it is said to be: from a field at its top, also by its sections, of which
// it can then show one alone.
export function Menu({
  label,
  target,
  entries,
  side = 'start',
  width,
  search = 'auto',
  returnFocus = true,
}: {
  label: string;
  target: ReactElement;
  entries: MenuEntry[];
  side?: 'start' | 'end';
  // In px, for items wider than the button, e.g. with what each is
  width?: number;
  search?: 'auto' | 'always' | 'by-section';
  // Whether the button has the focus again as it closes: not where an entry
  // gives the focus to something else, e.g. a field
  returnFocus?: boolean;
}) {
  const position = side === 'end' ? 'bottom-end' : 'bottom-start';
  if (search !== 'auto' || entries.filter((entry) => 'label' in entry).length > SEARCHED) {
    return (
      <SearchMenu
        label={label}
        target={target}
        entries={entries}
        position={position}
        width={width}
        bySection={search === 'by-section'}
        returnFocus={returnFocus}
      />
    );
  }
  return (
    <MantineMenu
      aria-label={label}
      classNames={CLASSES}
      position={position}
      width={width}
      offset={4}
      middlewares={fitted}
      returnFocus={returnFocus}
    >
      <MantineMenu.Target>{target}</MantineMenu.Target>
      <Dropdown entries={entries} />
    </MantineMenu>
  );
}

// A menu at a point, e.g. where a right click was, in the box of the element
// it is in, which is positioned. It is open until an entry is chosen or it
// is closed.
export function PointMenu({
  label,
  at: [left, top],
  entries,
  onClose,
}: {
  label: string;
  at: [number, number];
  entries: MenuEntry[];
  onClose: () => void;
}) {
  return (
    <MantineMenu
      opened
      onChange={(open) => !open && onClose()}
      aria-label={label}
      classNames={CLASSES}
      position="bottom-start"
      offset={2}
      middlewares={fitted}
    >
      <MantineMenu.Target>
        <span className={styles.point} style={{ left, top }} />
      </MantineMenu.Target>
      <Dropdown entries={entries} />
    </MantineMenu>
  );
}

const Dropdown = ({ entries }: { entries: MenuEntry[] }) => (
  <MantineMenu.Dropdown data-scrolls={!entries.some((entry) => 'entries' in entry) || undefined}>
    {itemsOf(entries)}
  </MantineMenu.Dropdown>
);

function itemsOf(entries: MenuEntry[]): ReactNode {
  return entries.map((entry, i) => {
    if ('section' in entry) return <MantineMenu.Label key={i}>{entry.section}</MantineMenu.Label>;
    if ('line' in entry) return <MantineMenu.Divider key={i} />;
    if ('entries' in entry) return <Submenu key={i} {...entry} />;
    if (entry.onRemove) {
      return <RemovableItem key={i} action={entry} onRemove={entry.onRemove} />;
    }
    return (
      <MantineMenu.Item
        key={i}
        leftSection={entry.icon}
        rightSection={entry.picture}
        disabled={entry.disabled}
        data-current={entry.current || undefined}
        onClick={entry.onClick}
      >
        {entry.label}
        <Description text={entry.description} />
      </MantineMenu.Item>
    );
  });
}

// At the side with the room for it: the left, near the right edge of the
// window
const Submenu = ({ label, entries }: { label: string; entries: MenuEntry[] }) => (
  <MantineMenu.Sub middlewares={{ flip: true, shift: true }}>
    <MantineMenu.Sub.Target>
      <MantineMenu.Sub.Item>{label}</MantineMenu.Sub.Item>
    </MantineMenu.Sub.Target>
    <MantineMenu.Sub.Dropdown data-scrolls>{itemsOf(entries)}</MantineMenu.Sub.Dropdown>
  </MantineMenu.Sub>
);

// An item with its ×, which is a button within it, so that the item is none
function RemovableItem({ action, onRemove }: { action: MenuAction; onRemove: () => void }) {
  return (
    <MantineMenu.Item
      component="div"
      data-removable
      rightSection={<ItemRemoveButton label={action.removeLabel ?? 'Remove'} onClick={onRemove} />}
      onClick={action.onClick}
      onKeyDown={(event: KeyboardEvent<HTMLElement>) => {
        if (event.key === 'Delete') onRemove();
        else if (event.key === 'Enter' || event.key === ' ') event.currentTarget.click();
      }}
    >
      {action.label}
    </MantineMenu.Item>
  );
}
