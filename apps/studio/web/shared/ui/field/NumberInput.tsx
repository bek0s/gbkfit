import { useRef, useState, type ComponentProps } from 'react';
import { flushSync } from 'react-dom';
import { fitted } from '@/shared/lib/format';
import { InputBox } from './Box';
import { useRefusal } from './refused';

// The characters a number box shows of its value, at most (see fitted)
const BOX_CHARS = 8;

// A number, typed: a click (or Tab) selects it, whole, to type another
// over it; set as it is typed once it is a valid one (not before: e.g. not
// 0 on the way to 0.5), cleared once typed away, if it can be; Enter keeps
// it, Escape puts back the value it had as it took the focus (both leave
// it); or, settled, set only as it is left (of a value whose every change
// costs, e.g. the number of rings, which resamples the values of each:
// not 3 on the way to 30), Escape dropping what is typed. What is left
// and is no valid value stays as typed, marked, and the value is the one
// before it; it is an error of the screen (see refused).
// Shown to 6 digits, small and large ones with an exponent (see
// significant), fewer if they do not fit the box (see fitted; its value is
// kept whole, and says so in its tooltip). A box that takes a text too
// (an expression that the value follows) gives it as it is left.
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
  value: number | undefined;
  label: string;
  onChange: (value: number) => void;
  onClear?: () => void;
  // (what is left that is no number, if the box takes it)
  onText?: (text: string) => void;
  // (as it is left)
  onDone?: () => void;
  placeholder?: string;
  valid?: (value: number) => boolean;
  // (the valid values in words, e.g. '0 to 90')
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
  // (what is typed, null while it has no focus; also as a ref, for what
  // happens before the next render)
  const [typing, setTyping] = useState<string | null>(null);
  const typed = useRef<string | null>(null);
  const type = (text: string | null) => {
    typed.current = text;
    setTyping(text);
  };
  // (the value as it took the focus)
  const before = useRef<number | undefined>(undefined);
  // (what was left and is not valid, with the value then: shown until the
  // value changes, e.g. by its slider)
  const [refused, setRefused] = useState<{ text: string; value: number | undefined } | null>(null);
  const wrong = refused !== null && refused.value === value ? refused.text : null;
  // (not e.g. a minus alone, on the way to a number)
  const isText = (text: string) =>
    onText !== undefined && !/^[-+.]*$/.test(text) && Number.isNaN(Number(text));
  const isRefused = (text: string) => text !== '' && !isText(text) && !valid(Number(text));
  const set = (next: number | undefined) => {
    if (next === undefined) onClear?.();
    else if (next !== value) onChange(next);
  };
  const take = (text: string) => {
    if (text === '' && onClear) onClear();
    else if (text === '' || isText(text) || isRefused(text)) set(before.current);
    else set(Number(text));
  };
  const whole = value === undefined ? '' : String(value);
  const short = value === undefined ? '' : fitted(value, chars);
  const input = useRef<HTMLInputElement>(null);
  const why =
    wrong === null
      ? null
      : Number.isFinite(Number(wrong))
        ? `It can be ${allowed}`
        : 'Not a number';
  useRefusal(label, why === null ? null : `“${wrong}” · ${why}`, input);
  return (
    <InputBox
      ref={input}
      kind={wide ? 'text' : 'number'}
      className={className}
      aria-label={label}
      inputMode="decimal"
      value={typing ?? wrong ?? short}
      placeholder={placeholder}
      disabled={disabled}
      invalid={invalid || (typing === null && wrong !== null)}
      data-long={(typing !== null && typing.length > chars) || undefined}
      data-words={(typing !== null && isText(typing.trim())) || undefined}
      title={
        why ?? title ?? (Number(short) !== value ? whole : onText && 'A number, or an expression')
      }
      onFocus={(event) => {
        before.current = value;
        flushSync(() => type(wrong ?? whole));
        event.currentTarget.select();
      }}
      onChange={(event) => {
        type(event.target.value);
        if (!settled) take(event.target.value.trim());
      }}
      onBlur={() => {
        const text = typed.current?.trim();
        type(null);
        if (text !== undefined) {
          if (isText(text)) onText?.(text);
          else if (settled) take(text);
          setRefused(isRefused(text) ? { text, value: before.current } : null);
        }
        onDone?.();
      }}
      onKeyDown={(event) => {
        if (event.key === 'Escape') {
          type(null);
          setRefused(null);
          if (!settled) set(before.current);
        }
        if (event.key === 'Enter' || event.key === 'Escape') event.currentTarget.blur();
      }}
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
