// Inputs (of Mantine; see theme.ts), with the conventions of the Studio:
// a number field whose value is its text (blank: none), clamped to its
// range as it is left; the parts of the text of a quantity; a choice of a
// few (segments), or of several of a list; and a check.
import { Checkbox, SegmentedControl } from '@mantine/core';
import type { ComponentProps } from 'react';
import { ChoiceBox, NumberInput } from './fields';

// Several of a list of choices, or all of them (none chosen): a box whose
// menu toggles each (those chosen marked); those chosen that the list has
// not stay, to be taken out
export function Choices({
  items,
  value,
  onChange,
  label,
  all,
}: {
  items: string[];
  value: string[];
  onChange: (value: string[]) => void;
  label: string;
  all: string;
}) {
  const toggled = (item: string) =>
    value.includes(item) ? value.filter((v) => v !== item) : [...value, item];
  const text = value.length ? value.join(', ') : all;
  return (
    <ChoiceBox
      label={label}
      text={text}
      title={text}
      faint={value.length === 0}
      entries={[
        {
          label: all.charAt(0).toUpperCase() + all.slice(1),
          current: value.length === 0,
          onClick: () => onChange([]),
        },
        ...[...new Set([...items, ...value])].map((item) => ({
          label: item,
          current: value.includes(item),
          onClick: () => onChange(toggled(item)),
        })),
      ]}
    />
  );
}

// A number of a form that keeps its values as text (blank: none), in the
// number box of every screen (see NumberInput)
export function NumberField({
  value,
  onChange,
  ...box
}: { value: string; onChange: (value: string) => void } & Omit<
  ComponentProps<typeof NumberInput>,
  'value' | 'onChange' | 'onClear'
>) {
  return (
    <NumberInput
      {...box}
      value={value.trim() === '' ? undefined : Number(value)}
      onChange={(next) => onChange(String(next))}
      onClear={() => onChange('')}
    />
  );
}

// The number and the unit of the text of a quantity (e.g. '2.5 Angstrom');
// a text that does not start with a number is all unit
export function splitQuantity(text: string): [string, string] {
  const match = /^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(.*)$/.exec(text);
  return match ? [match[1], match[2].trim()] : ['', text.trim()];
}

// One of a few choices, as segments (one can be off, and say why on
// hover); small, in a line of text (e.g. the head of a parameter)
export function Segments<T extends string>({
  items,
  value,
  onChange,
  onAgain,
  label,
  small,
}: {
  items: { value: T; label: string; disabled?: boolean; title?: string }[];
  value: T | null;
  onChange: (value: T) => void;
  // What a click on the one chosen does (none: nothing; e.g. a preset laid
  // out anew)
  onAgain?: (value: T) => void;
  label: string;
  small?: boolean;
}) {
  return (
    <SegmentedControl
      onClick={
        onAgain &&
        ((event) =>
          value !== null &&
          event.target instanceof HTMLInputElement &&
          event.target.value === value &&
          onAgain(value))
      }
      data={items.map(({ value: each, label: text, disabled, title }) => ({
        value: each,
        label: (
          <span className="ui-segment" data-text={text} title={title}>
            {text}
          </span>
        ),
        disabled,
      }))}
      value={value ?? ''}
      onChange={(next) => onChange(next as T)}
      aria-label={label}
      size="xs"
      className={small ? 'ui-segments ui-segments-small' : 'ui-segments'}
    />
  );
}

// A check, with its label
export function Check({
  checked,
  onChange,
  label,
  title,
  disabled,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
  title?: string;
  disabled?: boolean;
}) {
  return (
    <Checkbox
      checked={checked}
      onChange={(event) => onChange(event.currentTarget.checked)}
      label={label}
      title={title}
      disabled={disabled}
      size="xs"
      className="ui-check"
    />
  );
}
