// The history of a value being edited: the values before the one shown, and
// those undone. Each is kept whole, never "as saved", so that undo gives back
// what was shown also once it is saved. Nothing here knows of React (see
// useHistory).

export interface History<T> {
  readonly past: readonly T[];
  // (null: what is saved)
  readonly shown: T | null;
  readonly future: readonly T[];
  // What is saved, with what follows from it filled in (null: nothing is):
  // shown, it is no edit
  readonly filled: T | null;
  // The gesture of the last edit, and when (null: what comes next is a step
  // of its own)
  readonly last: EditStep | null;
}

// An edit: of which gesture (see lib/gesture.ts), and when (ms)
export interface EditStep {
  readonly gesture: number;
  readonly at: number;
}

// The time within which the edits of one gesture are one step (ms: a number
// as it is typed, a slider as it is dragged), and the steps kept
const SAME_STEP = 1200;
const STEPS = 200;

export const NO_HISTORY: History<never> = {
  past: [],
  shown: null,
  future: [],
  filled: null,
  last: null,
};

// That of a value whose screen opens with edits of it (null: with none), all of them one step
export function begunWith<T>(saved: T | undefined, edited: T | null): History<T> {
  if (edited === null) return NO_HISTORY;
  return { ...NO_HISTORY, past: saved === undefined ? [] : [saved], shown: edited };
}

// Whether what is shown is what is saved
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

// What follows from the value shown filled in, e.g. as the library says it a
// moment after an edit: no step of its own, and of the value as saved, no
// edit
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

// Back to what is saved: a step, undone like any other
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

// As a value is saved (written: with what the save added to it): that is
// shown, as saved, unless the value was edited since
export function withSaved<T>(history: History<T>, value: T, written: T): History<T> {
  const shown = (history.shown ?? value) === value ? written : history.shown;
  return { ...history, shown, filled: written, last: null };
}

// As what is saved is another (saved here, or changed elsewhere): what is
// shown as saved follows it, unless it is the same (isSame)
export function followed<T>(
  history: History<T>,
  saved: T,
  isSame: (a: T, b: T) => boolean,
): History<T> {
  if (history.filled !== null && isSame(history.filled, saved)) return history;
  return { ...history, shown: isAsSaved(history) ? null : history.shown, filled: null };
}
