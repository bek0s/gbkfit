import {
  useRef,
  useState,
  type ChangeEvent,
  type FocusEvent,
  type KeyboardEvent,
  type RefObject,
} from 'react';
import { flushSync } from 'react-dom';
import { useRefusal } from './refused';

type Field = HTMLInputElement | HTMLTextAreaElement;

// What is typed in the box of a value: a click, or the Tab, selects the value, whole, to
// type another over it. It is set as it is typed once it is a valid one, not before, e.g.
// not 0 on the way to 0.5; or, if it waits, as the box is left. Enter leaves the box, and
// Escape leaves it with the value that it had as it took the focus. What is left and is no
// valid value stays as typed, marked, and the value is the one before it: an error of the
// screen (see refused).
export function useTyped<E extends Field>({
  value,
  whole,
  label,
  waits,
  refusal,
  set,
  putBack,
  onLeave,
  onDone,
}: {
  value: unknown;
  // The value as it is typed over
  whole: string;
  label: string;
  waits: boolean;
  // Why a text is no valid value; null: it is one, or on the way to one
  refusal: (text: string) => string | null;
  // Sets the value of a text; false: it says none, and the value before it stays
  set: (text: string) => boolean;
  // Sets the value that it had as it took the focus
  putBack: (before: unknown) => void;
  // With what was typed as it is left
  onLeave?: (text: string) => void;
  // As it is left, whatever was typed
  onDone?: () => void;
}) {
  // Null while it has no focus; also as a ref, for what happens before the next render
  const [typing, setTyping] = useState<string | null>(null);
  const typed = useRef<string | null>(null);
  const type = (text: string | null) => {
    typed.current = text;
    setTyping(text);
  };
  // The value as it took the focus, and its text then
  const before = useRef<unknown>(undefined);
  const start = useRef('');
  // What was left and is not valid, with the value then: shown until the value changes,
  // e.g. by its slider
  const [refused, setRefused] = useState<{ text: string; value: unknown } | null>(null);
  const wrong = refused !== null && refused.value === value ? refused.text : null;
  const why = wrong === null ? null : refusal(wrong);
  const field: RefObject<E | null> = useRef<E>(null);
  useRefusal(label, why === null ? null : `“${wrong}” · ${why}`, field);
  const take = (text: string) => {
    if (refusal(text) !== null || !set(text)) putBack(before.current);
  };
  return {
    // What it shows in place of the value, if anything
    text: typing ?? wrong,
    isTyping: typing !== null,
    // Whether it shows what was left and is no valid value, and why it is none
    isWrong: typing === null && wrong !== null,
    why,
    props: {
      ref: field,
      onFocus: (event: FocusEvent<E>) => {
        before.current = value;
        start.current = wrong ?? whole;
        flushSync(() => type(start.current));
        event.currentTarget.select();
      },
      onChange: (event: ChangeEvent<E>) => {
        type(event.target.value);
        if (!waits) take(event.target.value.trim());
      },
      onBlur: () => {
        const text = typed.current;
        type(null);
        if (text !== null && text !== start.current) {
          const left = text.trim();
          if (waits) take(left);
          onLeave?.(left);
          setRefused(refusal(left) === null ? null : { text: left, value: before.current });
        }
        onDone?.();
      },
      onKeyDown: (event: KeyboardEvent<E>) => {
        if (event.key === 'Escape') {
          type(null);
          setRefused(null);
          if (!waits) putBack(before.current);
        }
        if (event.key === 'Enter' || event.key === 'Escape') event.currentTarget.blur();
      },
    },
  };
}
