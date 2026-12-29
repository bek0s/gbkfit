import { Combobox, useCombobox } from '@mantine/core';
import {
  cloneElement,
  Fragment,
  useEffect,
  useState,
  type CSSProperties,
  type MouseEvent,
  type ReactElement,
} from 'react';
import { searchOf } from '@/shared/lib/search';
import { Description } from './Description';
import type { MenuAction, MenuEntry } from './entries';
import { fittedTo } from './placement';
import styles from './SearchMenu.module.css';

// The tallest it is, its width unless it is given one, and the least room
// under its button: with less, and more over it, it opens over it (px)
const TALLEST = 420;
const WIDTH = 260;
const LEAST = 260;

const fitted = fittedTo(TALLEST);
const CLASSES = {
  dropdown: styles.menu,
  search: styles.search,
  options: styles.options,
  groupLabel: styles.section,
  option: styles.option,
};

interface Group {
  section: string | null;
  tone?: string;
  // Whether a line parts it from the group before
  lined?: boolean;
  actions: MenuAction[];
}

// The groups of the actions of a menu; a submenu is a section named by its
// label
function groupsOf(entries: MenuEntry[]): Group[] {
  const groups: Group[] = [];
  for (const entry of entries) {
    if ('section' in entry) groups.push({ ...entry, actions: [] });
    else if ('line' in entry) groups.push({ section: null, lined: true, actions: [] });
    else if ('entries' in entry) {
      groups.push({ section: entry.label, actions: [] }, ...groupsOf(entry.entries));
    } else if (groups.length === 0) groups.push({ section: null, actions: [entry] });
    else groups[groups.length - 1].actions.push(entry);
  }
  return groups;
}

// A menu of many items, with a field at its top that finds them by their
// labels and what they are: it is typed in as the menu opens, the arrow keys
// move over those found, and Enter chooses one. By section, a button of each
// section under the field shows that section alone. The menu stays on the
// side of its button that it opened on until it closes, however many items
// are found.
export function SearchMenu({
  label,
  target,
  entries,
  position,
  width = WIDTH,
  bySection,
  returnFocus,
}: {
  label: string;
  target: ReactElement;
  entries: MenuEntry[];
  position: 'bottom-start' | 'bottom-end';
  width?: number;
  bySection: boolean;
  returnFocus: boolean;
}) {
  const [query, setQuery] = useState('');
  // The section shown alone; null: all
  const [only, setOnly] = useState<string | null>(null);
  const [isAbove, setAbove] = useState(false);
  const combobox = useCombobox({
    onDropdownOpen: () => combobox.focusSearchInput(),
    onDropdownClose: () => {
      combobox.resetSelectedOption();
      setQuery('');
      setOnly(null);
      if (returnFocus) giveBack();
    },
  });
  const { selectFirstOption, resetSelectedOption } = combobox;
  // Its button has the focus as it closes, unless what closed it took it, as a click on
  // a field does
  const giveBack = () =>
    requestAnimationFrame(() => {
      const isLeft = [document.body, combobox.searchRef.current].includes(
        document.activeElement as HTMLElement,
      );
      if (isLeft) combobox.targetRef.current?.focus();
    });
  const toggle = (event: MouseEvent<HTMLElement>) => {
    const { top, bottom } = event.currentTarget.getBoundingClientRect();
    const under = window.innerHeight - bottom;
    setAbove(under < LEAST && top > under);
    combobox.toggleDropdown();
  };
  // The first found is ready to be chosen, by Enter, once something is typed;
  // none is as the menu opens, which would look like the one pointed at
  const isOpen = combobox.dropdownOpened;
  useEffect(() => {
    if (isOpen && query.trim()) selectFirstOption();
    else if (isOpen) resetSelectedOption();
  }, [isOpen, query, selectFirstOption, resetSelectedOption]);

  const groups = groupsOf(entries);
  const all = groups.flatMap((group) => group.actions);
  const isFound = searchOf(query);
  const shown = groups
    .filter((group) => only === null || group.section === only)
    .map((group) => ({
      ...group,
      actions: group.actions.filter((each) => isFound(`${each.label} ${each.description ?? ''}`)),
    }))
    .filter((group) => group.actions.length > 0);
  const optionsOf = (actions: MenuAction[]) =>
    actions.map((action) => (
      <Option key={all.indexOf(action)} value={String(all.indexOf(action))} action={action} />
    ));
  return (
    <Combobox
      store={combobox}
      classNames={CLASSES}
      position={isAbove ? (position === 'bottom-end' ? 'top-end' : 'top-start') : position}
      width={width}
      offset={4}
      middlewares={fitted}
      onOptionSubmit={(value) => {
        combobox.closeDropdown();
        all[Number(value)].onClick();
      }}
    >
      <Combobox.Target withAriaAttributes={false}>
        {cloneElement(target as ReactElement<{ onClick?: typeof toggle }>, { onClick: toggle })}
      </Combobox.Target>
      <Combobox.Dropdown aria-label={label}>
        <Combobox.Search
          value={query}
          placeholder="Find"
          aria-label={`Find in: ${label}`}
          onChange={(event) => setQuery(event.currentTarget.value)}
        />
        {bySection && (
          <Filters
            sections={groups.filter((group) => group.section !== null)}
            only={only}
            onOnly={(section) => {
              setOnly(section);
              combobox.focusSearchInput();
            }}
          />
        )}
        <Combobox.Options>
          {shown.length === 0 && <Combobox.Empty>Nothing found</Combobox.Empty>}
          {shown.map((group, i) =>
            group.section ? (
              <Combobox.Group key={i} label={group.section}>
                {optionsOf(group.actions)}
              </Combobox.Group>
            ) : (
              <Fragment key={i}>
                {group.lined && i > 0 && <hr className={styles.rule} />}
                {optionsOf(group.actions)}
              </Fragment>
            ),
          )}
        </Combobox.Options>
      </Combobox.Dropdown>
    </Combobox>
  );
}

const Option = ({ value, action }: { value: string; action: MenuAction }) => (
  <Combobox.Option
    value={value}
    disabled={action.disabled}
    data-current={action.current || undefined}
  >
    <span className={styles.line}>
      {action.icon}
      <span className={styles.label}>{action.label}</span>
      {action.picture}
    </span>
    <Description text={action.description} />
  </Combobox.Option>
);

// A button of each section, in its tone, that shows it alone, and one of all
const Filters = ({
  sections,
  only,
  onOnly,
}: {
  sections: Group[];
  only: string | null;
  onOnly: (section: string | null) => void;
}) => (
  <div className={styles.filters} role="group" aria-label="Show">
    {[{ section: null, tone: undefined }, ...sections].map(({ section, tone }) => (
      <button
        key={section ?? ''}
        type="button"
        className={styles.filter}
        style={{ '--tone': tone } as CSSProperties}
        aria-pressed={only === section}
        data-toned={tone !== undefined || undefined}
        // The field keeps the focus
        onMouseDown={(event) => event.preventDefault()}
        onClick={() => onOnly(section)}
      >
        {section ?? 'All'}
      </button>
    ))}
  </div>
);
