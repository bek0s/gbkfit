// The undo history of a value, as React state (see history.ts).
import { useMemo, useRef, useState } from 'react';
import { gestureNow } from '@/shared/lib/gesture';
import {
  begunWith,
  followed,
  isAsSaved,
  redone,
  reverted,
  withSaved,
  undone,
  withEdit,
  withFill,
  type History,
} from './history';

export interface EditState<T> {
  // The value as edited; undefined until the value is read
  value: T | undefined;
  // Whether the value shown is the saved value; and the saved value with the additions of `fill`,
  // or null without additions
  isAsSaved: boolean;
  filled: T | null;
  edit: (change: (value: T) => T) => void;
  // Add to the value what follows from it. This is not an edit.
  fill: (change: (value: T) => T) => void;
  undo: () => void;
  redo: () => void;
  // Return to the saved value
  revert: () => void;
  // Record a save.
  //
  // value: The value that the user saved.
  // written: The value in the file, with what the save added.
  settle: (value: T, written: T) => void;
  canUndo: boolean;
  canRedo: boolean;
}

// isSame: Return whether two values have the same content in a file.
// edited: Unsaved edits that the screen opens with, or null.
export function useHistory<T>(
  saved: T | undefined,
  isSame: (a: T, b: T) => boolean,
  edited: T | null = null,
): EditState<T> {
  const [history, setHistory] = useState<History<T>>(() => begunWith(saved, edited));
  const [last, setLast] = useState(saved);
  if (saved !== last) {
    setLast(saved);
    if (saved !== undefined) setHistory(followed(history, saved, isSame));
  }
  const latest = useRef(saved);
  latest.current = saved;
  const actions = useMemo(() => {
    const change = (next: (history: History<T>, saved: T) => History<T>) => {
      const { current } = latest;
      if (current !== undefined) setHistory((history) => next(history, current));
    };
    return {
      edit: (edit: (value: T) => T) => {
        const step = { gesture: gestureNow(), at: Date.now() };
        change((history, saved) => withEdit(history, saved, edit(history.shown ?? saved), step));
      },
      fill: (fill: (value: T) => T) => change((history, saved) => withFill(history, saved, fill)),
      undo: () => change(undone),
      redo: () => change(redone),
      revert: () => change(reverted),
      settle: (value: T, written: T) => change((history) => withSaved(history, value, written)),
    };
  }, []);
  return {
    ...actions,
    value: history.shown ?? saved,
    isAsSaved: isAsSaved(history),
    filled: history.filled,
    canUndo: history.past.length > 0,
    canRedo: history.future.length > 0,
  };
}
