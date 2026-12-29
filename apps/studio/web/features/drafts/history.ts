// The edits of a block, with a history: the states before, the one shown
// (null: as saved, the block as the server has it) and those undone.
// Changes made within a moment of each other (the keys of a number as it
// is typed, a slider as it is dragged) are one step; a revert is a step of
// its own, undone like any other. The states kept are whole values, never
// "as saved", so that undo gives back what was shown even after a save.
import { useCallback, useRef, useState } from 'react';

// The time within which changes are one step (ms), and the steps kept
const STEP_MS = 600;
const STEPS = 100;

interface History<T> {
  past: T[];
  present: T | null;
  future: T[];
  // The value as saved, completed (see complete; null: not completed)
  completed: T | null;
}

interface Edits<T> {
  // The value as edited (null: as saved), and that as saved, completed
  // (see complete; null: not completed)
  value: T | null;
  completed: T | null;
  // Change it: to a value, to a change of the value shown (as saved, if not
  // edited), or to null, as saved (a revert)
  set: (next: T | null | ((current: T | null) => T | null)) => void;
  // Complete the value shown (e.g. with what follows from the last edit,
  // found a moment after it): not a step of its own
  complete: (change: (shown: T) => T) => void;
  // As a save has made the value saved the block as saved: shown as
  // saved, unless edited since; the history stays
  settle: (saved: T) => void;
  undo: () => void;
  redo: () => void;
  canUndo: boolean;
  canRedo: boolean;
}

export function useEdits<T>(saved: T | undefined): Edits<T> {
  const [history, setHistory] = useState<History<T>>({
    past: [],
    present: null,
    future: [],
    completed: null,
  });
  // (the value as saved, for the states kept; when the last change was)
  const savedRef = useRef(saved);
  savedRef.current = saved;
  const last = useRef(0);
  const set = useCallback((next: T | null | ((current: T | null) => T | null)) => {
    const now = Date.now();
    const merge = now - last.current < STEP_MS;
    last.current = now;
    setHistory((history) => {
      const { past, present } = history;
      const value =
        typeof next === 'function' ? (next as (current: T | null) => T | null)(present) : next;
      if (value === present) return history;
      const shown = present ?? savedRef.current;
      if (merge && value !== null && present !== null && past.length > 0)
        return { ...history, present: value, future: [] };
      return {
        ...history,
        past: shown === undefined ? past : [...past, shown].slice(-STEPS),
        present: value,
        future: [],
      };
    });
  }, []);
  const complete = useCallback((change: (shown: T) => T) => {
    setHistory((history) => {
      const shown = history.present ?? savedRef.current;
      const value = shown === undefined ? undefined : change(shown);
      if (value === undefined || value === shown) return history;
      const asSaved = history.present === null || history.present === history.completed;
      return { ...history, present: value, completed: asSaved ? value : history.completed };
    });
  }, []);
  const settle = useCallback((saved: T) => {
    last.current = 0;
    setHistory((history) => ({
      ...history,
      present: history.present === saved ? null : history.present,
      completed: null,
    }));
  }, []);
  const undo = useCallback(() => {
    last.current = 0;
    setHistory((history) => {
      const { past, present, future } = history;
      const shown = present ?? savedRef.current;
      if (past.length === 0 || shown === undefined) return history;
      return {
        ...history,
        past: past.slice(0, -1),
        present: past[past.length - 1],
        future: [shown, ...future],
      };
    });
  }, []);
  const redo = useCallback(() => {
    last.current = 0;
    setHistory((history) => {
      const { past, present, future } = history;
      const shown = present ?? savedRef.current;
      if (future.length === 0 || shown === undefined) return history;
      return { ...history, past: [...past, shown], present: future[0], future: future.slice(1) };
    });
  }, []);
  return {
    value: history.present,
    completed: history.completed,
    set,
    complete,
    settle,
    undo,
    redo,
    canUndo: history.past.length > 0,
    canRedo: history.future.length > 0,
  };
}
