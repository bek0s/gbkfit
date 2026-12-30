// The history of a value that a screen edits (see history.ts).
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
  // The value as edited, else as saved (undefined: not read)
  value: T | undefined;
  // Whether it is what is saved, and that with what follows from it filled in
  // (null: nothing is)
  isAsSaved: boolean;
  filled: T | null;
  edit: (change: (value: T) => T) => void;
  // Fill in what follows from the value shown: no edit
  fill: (change: (value: T) => T) => void;
  undo: () => void;
  redo: () => void;
  // Back to what is saved
  revert: () => void;
  // As a value is saved (written: with what the save added to it)
  settle: (value: T, written: T) => void;
  canUndo: boolean;
  canRedo: boolean;
}

// (isSame: whether two values are the same as saved; edited: what it was edited to before,
// null: it was not)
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
