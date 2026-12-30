// The undo history of a value: the values before the present one, and the values that were undone.
// Each value is stored whole. The history never stores "the saved value", because a save changes
// that, and undo must give back exactly what was shown.
//
// This module does not use React (see useHistory).

export interface History<T> {
  readonly past: readonly T[];
  // The value shown; null if it is the saved value
  readonly shown: T | null;
  readonly future: readonly T[];
  // The saved value with the additions of withFill; null without additions. It is not an edit.
  readonly filled: T | null;
  // The last edit; null if the next edit must start a new step
  readonly last: EditStep | null;
}

// The gesture that an edit is part of (see lib/gesture.ts), and the time of the edit (ms)
export interface EditStep {
  readonly gesture: number;
  readonly at: number;
}

// Edits of the same gesture within this time (ms) are one step, e.g. while a number is typed or a
// slider is dragged.
//
// The history keeps this many steps.
const SAME_STEP = 1200;
const STEPS = 200;

export const NO_HISTORY: History<never> = {
  past: [],
  shown: null,
  future: [],
  filled: null,
  last: null,
};

// The history of a screen that opens with unsaved edits, or null. All these edits are one step.
export function begunWith<T>(saved: T | undefined, edited: T | null): History<T> {
  if (edited === null) return NO_HISTORY;
  return { ...NO_HISTORY, past: saved === undefined ? [] : [saved], shown: edited };
}

// Whether the value shown is the saved value
export const isAsSaved = <T>({ shown, filled }: History<T>): boolean =>
  shown === null || shown === filled;

export function withEdit<T>(history: History<T>, saved: T, next: T, step: EditStep): History<T> {
  const { past, last } = history;
  const before = history.shown ?? saved;
  if (next === before) return history;
  const isSameStep = last?.gesture === step.gesture && step.at - last.at < SAME_STEP;
  return {
    ...history,
    past: isSameStep ? past : [...past, before].slice(-STEPS),
    shown: next,
    future: [],
    last: step,
  };
}

// Add to the value what follows from it, e.g. what the library says a moment after an edit. This is
// not a step. If the saved value is shown, it still counts as saved.
export function withFill<T>(history: History<T>, saved: T, fill: (value: T) => T): History<T> {
  const value = history.shown ?? saved;
  const next = fill(value);
  if (next === value) return history;
  return { ...history, shown: next, filled: isAsSaved(history) ? next : history.filled };
}

export function undone<T>(history: History<T>, saved: T): History<T> {
  const { past, shown, future } = history;
  const before = past.at(-1);
  if (before === undefined) return history;
  return {
    ...history,
    past: past.slice(0, -1),
    shown: before,
    future: [shown ?? saved, ...future],
    last: null,
  };
}

export function redone<T>(history: History<T>, saved: T): History<T> {
  const { past, shown, future } = history;
  const [next, ...others] = future;
  if (next === undefined) return history;
  return { ...history, past: [...past, shown ?? saved], shown: next, future: others, last: null };
}

// Return to the saved value. This is a step, so it can be undone.
export function reverted<T>(history: History<T>): History<T> {
  const { past, shown, filled } = history;
  if (shown === null || isAsSaved(history)) return history;
  return {
    ...history,
    past: [...past, shown].slice(-STEPS),
    shown: filled,
    future: [],
    last: null,
  };
}

// Record a save.
//
// value: The value that the user saved.
// written: The value in the file, with what the save added.
//
// The written value is shown, unless the user edited the value during the save.
export function withSaved<T>(history: History<T>, value: T, written: T): History<T> {
  const shown = (history.shown ?? value) === value ? written : history.shown;
  return { ...history, shown, filled: written, last: null };
}

// Take a new saved value, from a save here or a change elsewhere. If the saved value was shown, the
// new one is shown. Nothing changes if the new value is the same as the filled one.
export function followed<T>(
  history: History<T>,
  saved: T,
  isSame: (a: T, b: T) => boolean,
): History<T> {
  if (history.filled !== null && isSame(history.filled, saved)) return history;
  return { ...history, shown: isAsSaved(history) ? null : history.shown, filled: null };
}
