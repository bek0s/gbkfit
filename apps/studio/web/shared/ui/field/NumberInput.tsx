import type { ComponentProps } from 'react';
import { fitted } from '@/shared/lib/format';
import { InputBox } from './Box';
import { savedText } from './saved';
import { useTyped } from './useTyped';

// The most characters that a number box shows (see fitted)
const BOX_CHARS = 8;

// A field for a number (see useTyped). With `settled` the value changes only when the user leaves
// the field. That is for a number whose every change costs much, e.g. the number of rings, which
// should not become 3 on the way to 30.
//
// The number is shown with at most 6 digits, or fewer if they do not fit the box. The tooltip has
// the full value. With `onClear` the field can be left empty. With `onText` it also takes a text
// that is not a number, e.g. an expression for the value. A saved value that is not a number is
// shown as it is saved, and marked, until the user gives another one.
export function NumberInput({
  value,
  label,
  onChange,
  onClear,
  onText,
  onDone,
  placeholder,
  valid = Number.isFinite,
  allowed = 'a number',
  settled = false,
  chars = BOX_CHARS,
  wide,
  invalid = false,
  title,
  disabled,
  className,
}: {
  // undefined or null if there is no value
  value: unknown;
  label: string;
  onChange: (value: number) => void;
  onClear?: () => void;
  // Called when the user leaves the field with a text that is not a number
  onText?: (text: string) => void;
  // Called whenever the user leaves the field
  onDone?: () => void;
  placeholder?: string;
  valid?: (value: number) => boolean;
  // The valid values in words, e.g. '0 to 90'
  allowed?: string;
  settled?: boolean;
  chars?: number;
  // Whether the box is as wide as the box of a text, e.g. for a long placeholder
  wide?: boolean;
  // Whether the value has a problem, e.g. because the library refuses it
  invalid?: boolean;
  title?: string;
  disabled?: boolean;
  className?: string;
}) {
  const number = typeof value === 'number' ? value : undefined;
  const isUnread = number === undefined && value !== undefined && value !== null;
  // A text such as a single minus is the start of a number and does not count
  const isText = (text: string) =>
    onText !== undefined && !/^[-+.]*$/.test(text) && Number.isNaN(Number(text));
  const set = (next: number) => next !== value && onChange(next);
  const saved = isUnread ? savedText(value) : '';
  const whole = number === undefined ? saved : String(number);
  const short = number === undefined ? saved : fitted(number, chars);
  const { text, isTyping, isWrong, why, props } = useTyped<HTMLInputElement>({
    value,
    whole,
    label,
    waits: settled || isUnread,
    refusal: (typed) => {
      if (typed === '' || isText(typed) || valid(Number(typed))) return null;
      return Number.isFinite(Number(typed)) ? `It can be ${allowed}` : 'Not a number';
    },
    set: (typed) => {
      if (isText(typed) || (typed === '' && !onClear)) return false;
      if (typed === '') onClear?.();
      else set(Number(typed));
      return true;
    },
    // A saved value that is not a number has not been changed, so there is nothing to put back
    putBack: (before) => {
      if (before === undefined) onClear?.();
      else if (typeof before === 'number') set(before);
    },
    onLeave: (typed) => isText(typed) && onText?.(typed),
    onDone,
  });
  return (
    <InputBox
      {...props}
      kind={wide ? 'text' : 'number'}
      className={className}
      aria-label={label}
      inputMode="decimal"
      value={text ?? short}
      placeholder={placeholder}
      disabled={disabled}
      invalid={invalid || isWrong || (isUnread && !isTyping)}
      data-long={(isTyping && text !== null && text.length > chars) || undefined}
      data-words={(isTyping && text !== null && isText(text.trim())) || undefined}
      title={
        why ?? title ?? (Number(short) !== value ? whole : onText && 'A number, or an expression')
      }
    />
  );
}

// A number in a form that keeps its values as texts. An empty text means that there is no number.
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
