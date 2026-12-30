import type { ReactNode } from 'react';
import { Caret } from '../icons/signs';
import type { MenuEntry } from '../overlay/entries';
import { Menu } from '../overlay/Menu';
import { ChoiceButton } from './Box';
import { savedText } from './saved';

// The width of a menu whose choices have descriptions (px)
const DESCRIBED = 300;

export interface SelectOption<T> {
  value: T;
  label: string;
  // Shown under the label
  description?: string;
  disabled?: boolean;
}

// A choice among options that are listed in a menu, for the box of a row. The options can stand
// under headings. The box is faint if nothing is chosen, or if the shown choice is only the
// default. null means nothing, and can also be one of the options. A saved value that is not among
// the options is shown as it is saved, and marked.
export function Select<T extends string | number | boolean | null>({
  value,
  options,
  onChange,
  placeholder = 'Choose',
  byDefault,
  title,
  invalid,
  ...rest
}: {
  label: string;
  // undefined or null if nothing is chosen
  value: unknown;
  options: readonly (SelectOption<T> | { section: string })[];
  onChange: (value: T) => void;
  // The text of the box while nothing is chosen, unless null is one of the options
  placeholder?: string;
  byDefault?: boolean;
  // The tooltip of the box, if it is not simply the text in the box
  title?: string;
  width?: number;
  searchable?: boolean;
  invalid?: boolean;
  disabled?: boolean;
}) {
  const chosen = options.find(
    (option): option is SelectOption<T> => 'value' in option && option.value === (value ?? null),
  );
  const isNone = value === undefined || value === null;
  return (
    <ChoiceBox
      {...rest}
      text={chosen?.label ?? (isNone ? placeholder : savedText(value))}
      title={title}
      faint={isNone || byDefault}
      invalid={invalid || (!isNone && !chosen)}
      entries={options.map((option) =>
        'section' in option
          ? option
          : {
              label: option.label,
              description: option.description,
              disabled: option.disabled,
              current: option === chosen,
              onClick: () => option !== chosen && onChange(option.value),
            },
      )}
    />
  );
}

// A choice of several items of a list. If none is chosen, all of them count as chosen. A chosen
// item that is no longer in the list stays in the menu, so that the user can remove it.
export function MultiSelect({
  label,
  value,
  options,
  all,
  onChange,
}: {
  label: string;
  value: string[];
  options: string[];
  // The word for all items, e.g. 'everything'
  all: string;
  onChange: (value: string[]) => void;
}) {
  const toggled = (option: string) =>
    value.includes(option) ? value.filter((each) => each !== option) : [...value, option];
  const text = value.length ? value.join(', ') : all;
  return (
    <ChoiceBox
      label={label}
      text={text}
      faint={value.length === 0}
      entries={[
        {
          label: all.charAt(0).toUpperCase() + all.slice(1),
          current: value.length === 0,
          onClick: () => onChange([]),
        },
        ...[...new Set([...options, ...value])].map((option) => ({
          label: option,
          current: value.includes(option),
          onClick: () => onChange(toggled(option)),
        })),
      ]}
    />
  );
}

// A box of a row that opens a menu with entries of any kind, e.g. choices and actions. The box is
// faint if nothing is chosen.
export function ChoiceBox({
  label,
  text,
  title = typeof text === 'string' ? text : undefined,
  entries,
  width,
  searchable,
  faint,
  invalid,
  disabled,
  returnFocus,
}: {
  label: string;
  text: ReactNode;
  title?: string;
  entries: MenuEntry[];
  width?: number;
  searchable?: boolean;
  faint?: boolean;
  invalid?: boolean;
  disabled?: boolean;
  returnFocus?: boolean;
}) {
  const isDescribed = entries.some((entry) => 'description' in entry && entry.description);
  return (
    <Menu
      label={label}
      width={width ?? (isDescribed ? DESCRIBED : undefined)}
      search={searchable ? 'always' : 'auto'}
      returnFocus={returnFocus}
      entries={entries}
      target={
        <ChoiceButton
          title={title}
          faint={faint}
          invalid={invalid}
          disabled={disabled}
          end={<Caret />}
        >
          {text}
        </ChoiceButton>
      }
    />
  );
}
