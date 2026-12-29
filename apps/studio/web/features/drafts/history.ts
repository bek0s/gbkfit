// The history of a value being edited: the values before the one shown, and
// those undone. Each is kept whole, never "as saved", so that undo gives back
// what was shown also once it is saved. Nothing here knows of React (see
// useHistory).

export interface History<T> {
  readonly past: readonly T[];
  // (null: as saved)
  readonly shown: T | null;
  readonly future: readonly T[];
  // The value as saved, with what follows from it filled in (null: nothing
  // does): shown, it is no edit
  readonly filled: T | null;
  // The gesture of the last edit, and when (null: what comes next is a step
  // of its own)
  readonly last: Step | null;
}

// An edit: of which gesture (see lib/gesture.ts), and when (ms)
export interface Step {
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

export function withEdit<T>(history: History<T>, saved: T, next: T, step: Step): History<T> {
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
  const isAsSaved = history.shown === null || history.shown === history.filled;
  return { ...history, shown: next, filled: isAsSaved ? next : history.filled };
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
  const { past, shown } = history;
  if (shown === null) return history;
  return { ...history, past: [...past, shown].slice(-STEPS), shown: null, future: [], last: null };
}

// As a value is saved: it is shown as saved, unless it was edited since
export function settled<T>(history: History<T>, value: T): History<T> {
  const shown = history.shown === value ? null : history.shown;
  return { ...history, shown, filled: null, last: null };
}
