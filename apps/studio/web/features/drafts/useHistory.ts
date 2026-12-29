// The history of a value that a screen edits (see history.ts).
import { useMemo, useRef, useState } from 'react';
import { gestureNow } from '@/shared/lib/gesture';
import {
  NO_HISTORY,
  redone,
  reverted,
  settled,
  undone,
  withEdit,
  withFill,
  type History,
} from './history';

export interface Edits<T> {
  // The value as edited, else as saved (undefined: not read)
  value: T | undefined;
  // Whether it is shown as saved, and what it is then with what follows from
  // it filled in (null: nothing does)
  isAsSaved: boolean;
  filled: T | null;
  edit: (change: (value: T) => T) => void;
  // Fill in what follows from the value shown: no edit
  fill: (change: (value: T) => T) => void;
  undo: () => void;
  redo: () => void;
  // Back to what is saved
  revert: () => void;
  // As a value is saved
  settle: (value: T) => void;
  canUndo: boolean;
  canRedo: boolean;
}

export function useHistory<T>(saved: T | undefined): Edits<T> {
  const [history, setHistory] = useState<History<T>>(NO_HISTORY);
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
      settle: (value: T) => change((history) => settled(history, value)),
    };
  }, []);
  return {
    ...actions,
    value: history.shown ?? saved,
    isAsSaved: history.shown === null,
    filled: history.filled,
    canUndo: history.past.length > 0,
    canRedo: history.future.length > 0,
  };
}
