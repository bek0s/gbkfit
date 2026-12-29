// Overlays (of Mantine; see theme.ts): a dialog over the page, shown while
// it is mounted (Escape, or a click beside it, closes it; it keeps the
// focus while open, and gives it back as it closes), and a menu that drops
// from a button (its items move with the arrow keys): as wide as it, from
// its left, or, of a small button (e.g. of an icon), as wide as its items,
// from its right, or, of a tall one, at its side. A menu is never taller
// than the window lets it be, and then scrolls; one of many items (more
// than SEARCHED) has a field at its top that finds them, and a list at
// most MENU_MOST tall.
import { Combobox, Menu, Modal, Popover, useCombobox, type PopoverProps } from '@mantine/core';
import {
  cloneElement,
  Fragment,
  useEffect,
  useState,
  type KeyboardEvent,
  type MouseEvent,
  type ReactElement,
  type ReactNode,
} from 'react';

// The most a menu that finds is tall (px), and the most items a menu (or
// a list, e.g. of a popover) has without a field to find them
const MENU_MOST = 420;
// The least room under its button of a menu that finds (px): with less, and
// more over it, it opens over it
const MENU_LEAST = 260;
const SEARCHED = 10;
// The width of a menu that finds, unless it is given one (px)
const FOUND = 260;

// (the menu on the side of its button with the more room, as tall as that
// room lets it be, less a margin, and at most `most` px; as wide as its
// items, one a line, but at least as wide as its button, and within the
// window)
function fittedTo(most: number): PopoverProps['middlewares'] {
  return {
    flip: true,
    shift: true,
    size: {
      apply: ({ availableHeight, availableWidth, elements, rects }) => {
        elements.floating.style.maxHeight = `${Math.max(140, Math.min(most, availableHeight - 12))}px`;
        elements.floating.style.minWidth = `${Math.round(rects.reference.width)}px`;
        elements.floating.style.maxWidth = `${Math.max(200, Math.min(MENU_WIDEST, availableWidth - 12))}px`;
      },
    },
  };
}

// (a menu of a few items and their sections, e.g. New, whole while the
// window has the room; one that finds, whose list is long, at most
// MENU_MOST tall)
const fitted = fittedTo(Infinity);
const fittedList = fittedTo(MENU_MOST);

// The widest a menu is (px), unless it is given a width
const MENU_WIDEST = 420;

// (wide: for more than a form, e.g. the settings)
export function Dialog({
  title,
  onClose,
  wide,
  children,
}: {
  title: ReactNode;
  onClose: () => void;
  wide?: boolean;
  children: ReactNode;
}) {
  return (
    <Modal
      opened
      onClose={onClose}
      title={title}
      size={wide ? 640 : 'md'}
      yOffset="12vh"
      className="ui-dialog"
    >
      {children}
    </Modal>
  );
}

// A list in a dialog, which scrolls if it is long: names, as their files
// have them, each with a few words at its end (e.g. its size); faint, of
// what is left out
export function DialogList({
  label,
  items,
  isFaint = false,
}: {
  label: string;
  items: { key: string; name: string; note: ReactNode }[];
  isFaint?: boolean;
}) {
  return (
    // oxlint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- the keys scroll it
    <ul className="dialog-list" aria-label={label} tabIndex={0} data-faint={isFaint || undefined}>
      {items.map(({ key, name, note }) => (
        <li key={key}>
          <span className="mono">{name}</span>
          <small>{note}</small>
        </li>
      ))}
    </ul>
  );
}

// A panel that opens from a button of a bar (which has target as what it
// holds), with more than a menu can hold (e.g. a list with buttons):
// Escape, or a click elsewhere, closes it; content is given what closes it
export function DropPanel({
  target,
  title,
  buttonClass,
  position,
  width,
  className,
  children,
}: {
  target: ReactNode;
  title: string;
  buttonClass: string;
  position: PopoverProps['position'];
  width: number;
  className: string;
  children: (close: () => void) => ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const close = () => setOpen(false);
  useEffect(() => {
    if (!open) return;
    const onKey = (event: globalThis.KeyboardEvent) => event.key === 'Escape' && setOpen(false);
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open]);
  return (
    <Popover opened={open} onChange={setOpen} position={position} offset={5} width={width}>
      <Popover.Target>
        <button type="button" className={buttonClass} title={title} onClick={() => setOpen(!open)}>
          {target}
        </button>
      </Popover.Target>
      <Popover.Dropdown className={className} aria-label={title}>
        {children(close)}
      </Popover.Dropdown>
    </Popover>
  );
}

// An item of a menu: an action (current: the one in use; with an icon
// before its label, and a picture after it, at the end of the item, e.g. a
// swatch), a line between groups of items, or the label of the items after
// it; an action can say what it is under its label, and be disabled (its
// description then says why); and one of a list that the user can shorten
// (e.g. of what was opened last) can be taken off it: by a × under the
// mouse, or the Delete key
export type MenuEntry =
  | {
      label: string;
      onClick: () => void;
      current?: boolean;
      icon?: ReactNode;
      picture?: ReactNode;
      description?: string;
      disabled?: boolean;
      onRemove?: () => void;
      removeLabel?: string;
    }
  | { line: true }
  // (a heading; with a tone, a CSS colour, its filter chip takes it, see
  // DropMenu's filters)
  | { section: string; tone?: string }
  // (a submenu: its entries open at the side of its label)
  | { label: string; entries: MenuEntry[] };

export function DropMenu({
  target,
  entries,
  label,
  at = 'start',
  width,
  returnFocus = true,
  filters = false,
  search = false,
}: {
  target: ReactElement;
  entries: MenuEntry[];
  label: string;
  // (from its left, its right, or, of a tall button, at its left from its
  // top)
  at?: 'start' | 'end' | 'side';
  // Its width (px), for items wider than the button, e.g. with what each is
  width?: number;
  // Whether the target has the focus again as it closes (not when an entry
  // gives it to something else, e.g. an input)
  returnFocus?: boolean;
  // Whether a menu that finds has a chip of each of its sections, which
  // shows that section alone (and one of all)
  filters?: boolean;
  // Whether it finds whatever its length (e.g. a choice of the kind of
  // another: as the menu that adds a component); else from SEARCHED entries
  search?: boolean;
}) {
  const position = at === 'side' ? 'left-start' : at === 'end' ? 'bottom-end' : 'bottom-start';
  if (search || entries.filter((entry) => 'label' in entry).length > SEARCHED) {
    // (a menu that finds has no submenus: their entries are under their
    // label, as a section)
    const flat = entries.flatMap((entry) =>
      'entries' in entry ? [{ section: entry.label }, ...entry.entries] : [entry],
    );
    return (
      <SearchMenu
        target={target}
        entries={flat}
        label={label}
        position={position}
        width={width ?? FOUND}
        filters={filters}
      />
    );
  }
  return (
    <Menu
      position={position}
      width={width}
      offset={4}
      returnFocus={returnFocus}
      middlewares={fitted}
      // (a menu with a submenu does not scroll: a scrolling menu would clip
      // its submenu, which is drawn within it; such a menu is short)
      classNames={{
        dropdown: entries.some((entry) => 'entries' in entry)
          ? 'ui-menu'
          : 'ui-menu ui-menu-scroll',
      }}
      aria-label={label}
    >
      <Menu.Target>{target}</Menu.Target>
      <Menu.Dropdown>{menuItems(entries)}</Menu.Dropdown>
    </Menu>
  );
}

// A menu at a point (e.g. where a right click was, in the box of the
// element it is in, which is positioned), open until an entry is chosen or
// it is closed
export function PointMenu({
  at,
  entries,
  label,
  onClose,
}: {
  at: [number, number];
  entries: MenuEntry[];
  label: string;
  onClose: () => void;
}) {
  return (
    <Menu
      opened
      onChange={(open) => !open && onClose()}
      position="bottom-start"
      offset={2}
      middlewares={fitted}
      classNames={{ dropdown: 'ui-menu ui-menu-scroll' }}
      aria-label={label}
    >
      <Menu.Target>
        <span className="ui-point-menu" style={{ left: at[0], top: at[1] }} />
      </Menu.Target>
      <Menu.Dropdown>{menuItems(entries)}</Menu.Dropdown>
    </Menu>
  );
}

function menuItems(entries: MenuEntry[]): ReactNode {
  return entries.map((entry, i) =>
    'section' in entry ? (
      <Menu.Label key={`section-${i}`}>{entry.section}</Menu.Label>
    ) : 'entries' in entry ? (
      // (at the side with the room for it: the left, near the right edge
      // of the window)
      <Menu.Sub key={`sub-${entry.label}-${i}`} middlewares={{ flip: true, shift: true }}>
        <Menu.Sub.Target>
          <Menu.Sub.Item>{entry.label}</Menu.Sub.Item>
        </Menu.Sub.Target>
        <Menu.Sub.Dropdown className="ui-menu ui-menu-scroll">
          {menuItems(entry.entries)}
        </Menu.Sub.Dropdown>
      </Menu.Sub>
    ) : 'line' in entry ? (
      <Menu.Divider key={`line-${i}`} />
    ) : entry.onRemove ? (
      <RemovableItem key={`${entry.label}-${i}`} entry={entry} onRemove={entry.onRemove} />
    ) : (
      <Menu.Item
        key={`${entry.label}-${i}`}
        onClick={entry.onClick}
        disabled={entry.disabled}
        leftSection={entry.icon}
        rightSection={entry.picture}
        data-current={entry.current || undefined}
      >
        {entry.label}
        {entry.description && <div className="ui-menu-description">{entry.description}</div>}
      </Menu.Item>
    ),
  );
}

type Action = Extract<MenuEntry, { onClick: () => void }>;

// (an item with its ×, a button within it: so it is no button itself)
function RemovableItem({ entry, onRemove }: { entry: Action; onRemove: () => void }) {
  return (
    <Menu.Item
      component="div"
      className="ui-removable"
      onClick={entry.onClick}
      onKeyDown={(event: KeyboardEvent) => {
        if (event.key === 'Delete') onRemove();
        else if (event.key === 'Enter' || event.key === ' ')
          (event.currentTarget as HTMLElement).click();
      }}
      rightSection={<RemoveButton label={entry.removeLabel ?? 'Remove'} onRemove={onRemove} />}
    >
      {entry.label}
    </Menu.Item>
  );
}

// The × of an item of a list (which has the class ui-removable), seen while
// the mouse is on the item
export function RemoveButton({ label, onRemove }: { label: string; onRemove: () => void }) {
  return (
    <button
      type="button"
      className="ui-remove"
      tabIndex={-1}
      aria-label={label}
      title={label}
      onClick={(event) => {
        event.stopPropagation();
        onRemove();
      }}
    >
      ×
    </button>
  );
}

// A menu of many items, with a field at its top that finds them (by their
// labels and what they are): typed in as it opens, the arrow keys move
// over those found, and Enter chooses one; with filters, under the field a
// chip of each of its sections, which shows that section alone. It is on
// the side of its button that it opened on until it closes, however many
// items are found.
function SearchMenu({
  target,
  entries,
  label,
  position,
  width,
  filters,
}: {
  target: ReactElement;
  entries: MenuEntry[];
  label: string;
  position: 'left-start' | 'bottom-end' | 'bottom-start';
  width: number;
  filters: boolean;
}) {
  const [query, setQuery] = useState('');
  // (the section shown alone, by its filter chip; null: all)
  const [only, setOnly] = useState<string | null>(null);
  const [isAbove, setAbove] = useState(false);
  const toggle = (event: MouseEvent<HTMLElement>) => {
    const { top, bottom } = event.currentTarget.getBoundingClientRect();
    const under = window.innerHeight - bottom;
    setAbove(under < MENU_LEAST && top > under);
    combobox.toggleDropdown();
  };
  const combobox = useCombobox({
    onDropdownClose: () => {
      combobox.resetSelectedOption();
      setQuery('');
      setOnly(null);
    },
    onDropdownOpen: () => combobox.focusSearchInput(),
  });
  // (the first found ready to be chosen, by Enter, once something is
  // typed; none as it opens, which would look like the one pointed at;
  // the arrows choose from the first)
  const opened = combobox.dropdownOpened;
  useEffect(() => {
    if (opened && query.trim()) combobox.selectFirstOption();
    else if (opened) combobox.resetSelectedOption();
  }, [opened, query, combobox]);
  // (the items by their sections, those found)
  const actions: Action[] = [];
  const groups: { section: string | null; tone?: string; lined?: boolean; items: number[] }[] = [];
  for (const entry of entries) {
    if ('section' in entry) groups.push({ section: entry.section, tone: entry.tone, items: [] });
    else if ('line' in entry) groups.push({ section: null, lined: true, items: [] });
    // (submenus come flat, see DropMenu)
    else if ('onClick' in entry) {
      if (groups.length === 0) groups.push({ section: null, items: [] });
      groups[groups.length - 1].items.push(actions.push(entry) - 1);
    }
  }
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const found = (action: Action) =>
    words.every((word) =>
      `${action.label} ${action.description ?? ''}`.toLowerCase().includes(word),
    );
  const shown = groups
    .filter((group) => only === null || group.section === only)
    .map((group) => ({ ...group, items: group.items.filter((i) => found(actions[i])) }))
    .filter((group) => group.items.length > 0);
  const chips = filters
    ? [
        { section: null as string | null, tone: undefined as string | undefined },
        ...groups.filter((g) => g.section !== null),
      ]
    : [];
  const options = (items: number[]) =>
    items.map((i) => {
      const action = actions[i];
      return (
        <Combobox.Option
          key={i}
          value={String(i)}
          disabled={action.disabled}
          data-current={action.current || undefined}
        >
          <span className="ui-search-option">
            {action.icon}
            <span>{action.label}</span>
            {action.picture}
          </span>
          {action.description && <div className="ui-menu-description">{action.description}</div>}
        </Combobox.Option>
      );
    });
  return (
    <Combobox
      store={combobox}
      position={
        isAbove && position !== 'left-start'
          ? position === 'bottom-end'
            ? 'top-end'
            : 'top-start'
          : position
      }
      width={width}
      offset={4}
      middlewares={fittedList}
      classNames={{ dropdown: 'ui-menu ui-search-menu' }}
      onOptionSubmit={(value) => {
        combobox.closeDropdown();
        actions[Number(value)].onClick();
      }}
    >
      <Combobox.Target withAriaAttributes={false}>
        {cloneElement(
          target as ReactElement<{ onClick?: (event: MouseEvent<HTMLElement>) => void }>,
          { onClick: toggle },
        )}
      </Combobox.Target>
      <Combobox.Dropdown aria-label={label}>
        <Combobox.Search
          value={query}
          onChange={(event) => setQuery(event.currentTarget.value)}
          placeholder="Find"
          aria-label={`Find in: ${label}`}
        />
        {chips.length > 0 && (
          <div className="ui-filters" role="group" aria-label="Show">
            {chips.map((chip) => (
              <button
                key={chip.section ?? ''}
                type="button"
                className="ui-filter"
                aria-pressed={only === chip.section}
                data-tone={chip.tone ? '' : undefined}
                style={chip.tone ? { ['--filter-tone' as string]: chip.tone } : undefined}
                onMouseDown={(event) => event.preventDefault()}
                onClick={() => {
                  setOnly(chip.section);
                  combobox.focusSearchInput();
                }}
              >
                {chip.section ?? 'All'}
              </button>
            ))}
          </div>
        )}
        <Combobox.Options className="ui-search-options">
          {shown.length === 0 ? (
            <Combobox.Empty>Nothing found</Combobox.Empty>
          ) : (
            shown.map((group, g) =>
              group.section ? (
                <Combobox.Group key={g} label={group.section}>
                  {options(group.items)}
                </Combobox.Group>
              ) : (
                <Fragment key={g}>
                  {group.lined && g > 0 && <hr className="ui-menu-line" />}
                  {options(group.items)}
                </Fragment>
              ),
            )
          )}
        </Combobox.Options>
      </Combobox.Dropdown>
    </Combobox>
  );
}
