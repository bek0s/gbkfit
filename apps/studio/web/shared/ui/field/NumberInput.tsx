import type { ComponentProps } from 'react';
import { fitted } from '@/shared/lib/format';
import { InputBox } from './Box';
import { savedText } from './saved';
import { useTyped } from './useTyped';

// The characters a number box shows of its value, at most (see fitted)
const BOX_CHARS = 8;

// A number, typed (see useTyped), cleared once typed away, if it can be;
// or, settled, set only as it is left (of a value whose every change
// costs, e.g. the number of rings, which resamples the values of each:
// not 3 on the way to 30).
// Shown to 6 digits, small and large ones with an exponent (see
// significant), fewer if they do not fit the box (see fitted; its value is
// kept whole, and says so in its tooltip). A box that takes a text too
// (an expression that the value follows) gives it as it is left. A value
// that is no number shows as it is saved, marked, until it is left with
// another.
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
  // None given: undefined or null
  value: unknown;
  label: string;
  onChange: (value: number) => void;
  onClear?: () => void;
  // What is left that is no number, if the box takes it
  onText?: (text: string) => void;
  // As it is left
  onDone?: () => void;
  placeholder?: string;
  valid?: (value: number) => boolean;
  // The valid values in words, e.g. '0 to 90'
  allowed?: string;
  settled?: boolean;
  chars?: number;
  // Whether it is as wide as a text, e.g. for a long placeholder
  wide?: boolean;
  // Whether its value has a problem (e.g. the library refuses it)
  invalid?: boolean;
  title?: string;
  disabled?: boolean;
  className?: string;
}) {
  const number = typeof value === 'number' ? value : undefined;
  const isUnread = number === undefined && value !== undefined && value !== null;
  // Not e.g. a minus alone, on the way to a number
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
    // One that is no number was never set over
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

// A number of a form that keeps its values as text, blank for none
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
