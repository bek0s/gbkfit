import type { ReactNode } from 'react';
import { Caret } from '../icons/signs';
import type { MenuEntry } from '../overlay/entries';
import { Menu } from '../overlay/Menu';
import { ChoiceButton } from './Box';
import { savedText } from './saved';

// The width of a menu that says what its choices are (px)
const DESCRIBED = 300;

export interface SelectOption<T> {
  value: T;
  label: string;
  // What it is, under its label
  description?: string;
  disabled?: boolean;
}

// One of a few choices, in the box of a row: what is chosen, faint if that
// is none (null, which can be a choice too) or if it is so by default, and a
// menu of the choices, under headings if some are among them. The menu is as
// wide as they are, or as the box, or wider if it says what they are. A value that is none
// of the choices shows as it is saved, marked.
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
  // None given: undefined or null
  value: unknown;
  options: readonly (SelectOption<T> | { section: string })[];
  onChange: (value: T) => void;
  // What it says while none is chosen, unless none is a choice
  placeholder?: string;
  byDefault?: boolean;
  // The tooltip of the box, if it says more than what is chosen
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

// Several of a list of choices, or all of them, which is none chosen: a box
// whose menu puts each in or takes it out. Those chosen that the list has not
// stay, to be taken out.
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
  // What all of them are called, e.g. 'everything'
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

// The box of a row that a menu of anything opens from, e.g. of choices
// beside what else can be done: what it says, faint if that is of nothing
// chosen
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
