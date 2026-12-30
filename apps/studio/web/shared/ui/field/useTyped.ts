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

// The text in the box of a value. A click or the Tab key selects the whole text, so that the user
// can type over it. The value changes as soon as the text is a valid value. With `waits` it changes
// only when the user leaves the box. Enter leaves the box. Escape leaves it and puts back the value
// from before.
//
// A text that is not a valid value stays in the box and is marked. The value stays as it was
// before, and the text counts as an error of the screen (see refused).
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
  // The text of the value while the user edits it
  whole: string;
  label: string;
  waits: boolean;
  // Why a text is not a valid value; null if it is valid, or could become valid as the user types
  // on
  refusal: (text: string) => string | null;
  // Set the value of a text. Returns false if the text says no value; the old value then stays.
  set: (text: string) => boolean;
  // Set the value from the time when the box took the focus
  putBack: (before: unknown) => void;
  // Called with the typed text when the user leaves the box
  onLeave?: (text: string) => void;
  // Called when the user leaves the box, whether the text has changed or not
  onDone?: () => void;
}) {
  // The typed text; null while the box has no focus. The ref has the same text for events that come
  // before the next render.
  const [typing, setTyping] = useState<string | null>(null);
  const typed = useRef<string | null>(null);
  const type = (text: string | null) => {
    typed.current = text;
    setTyping(text);
  };
  // The value and its text from the time when the box took the focus
  const before = useRef<unknown>(undefined);
  const start = useRef('');
  // A text that was not valid when the user left the box, and the value at that time. The box shows
  // the text until the value changes, e.g. by the slider.
  const [refused, setRefused] = useState<{ text: string; value: unknown } | null>(null);
  const wrong = refused !== null && refused.value === value ? refused.text : null;
  const why = wrong === null ? null : refusal(wrong);
  const field: RefObject<E | null> = useRef<E>(null);
  useRefusal(label, why === null ? null : `“${wrong}” · ${why}`, field);
  const take = (text: string) => {
    if (refusal(text) !== null || !set(text)) putBack(before.current);
  };
  return {
    // The text to show in place of the value; null for the value itself
    text: typing ?? wrong,
    isTyping: typing !== null,
    // Whether the shown text is not valid, and why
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
