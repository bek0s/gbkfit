import { expect, test } from 'vitest';
import {
  begunWith,
  followed,
  isAsSaved,
  NO_HISTORY,
  redone,
  reverted,
  withSaved,
  undone,
  withEdit,
  withFill,
  type History,
} from './history';

const SAVED = 'saved';

// A history of edits. Each edit is a gesture of its own, unless its gesture and its time (ms) are
// given.
const edited = (...edits: [value: string, gesture?: number, at?: number][]) =>
  edits.reduce<History<string>>(
    (history, [value, gesture, at = 0], i) =>
      withEdit(history, SAVED, value, { gesture: gesture ?? 100 + i, at }),
    NO_HISTORY,
  );

// The values shown after each undo, back to the first value
function allUndone(history: History<string>): (string | null)[] {
  const shown = [];
  for (let at = history; at.past.length > 0;) {
    at = undone(at, SAVED);
    shown.push(at.shown);
  }
  return shown;
}

test('edits are undone one by one, and done again', () => {
  const history = edited(['a'], ['b']);
  expect(allUndone(history)).toEqual(['a', SAVED]);
  const back = undone(undone(history, SAVED), SAVED);
  expect(redone(back, SAVED).shown).toBe('a');
  expect(redone(redone(back, SAVED), SAVED)).toMatchObject({ shown: 'b', future: [] });
  // Undo at the start and redo at the end change nothing.
  expect(undone(back, SAVED)).toBe(back);
  expect(redone(history, SAVED)).toBe(history);
});

test('the edits of one gesture are one step', () => {
  const history = edited(['a'], ['b1', 1, 0], ['b2', 1, 1000], ['b3', 1, 2000]);
  expect(history.shown).toBe('b3');
  expect(allUndone(history)).toEqual(['a', SAVED]);
});

test('a pause, or another gesture, begins another step', () => {
  expect(allUndone(edited(['a', 1, 0], ['b', 1, 1200]))).toEqual(['a', SAVED]);
  expect(allUndone(edited(['a', 1, 0], ['b', 2, 10]))).toEqual(['a', SAVED]);
});

test('an edit after an undo is a step, also of the same gesture, and drops what was undone', () => {
  const history = undone(edited(['a', 1, 0], ['b', 2, 10]), SAVED);
  const next = withEdit(history, SAVED, 'c', { gesture: 2, at: 20 });
  expect(next.future).toEqual([]);
  expect(allUndone(next)).toEqual(['a', SAVED]);
});

test('an edit that changes nothing is none', () => {
  const history = edited(['a']);
  expect(withEdit(history, SAVED, 'a', { gesture: 5, at: 0 })).toBe(history);
  expect(edited([SAVED])).toBe(NO_HISTORY);
});

test('a revert is a step, undone like any other', () => {
  const history = reverted(edited(['a'], ['b']));
  expect(history.shown).toBe(null);
  expect(allUndone(history)).toEqual(['b', 'a', SAVED]);
  expect(reverted(history)).toBe(history);
});

test('two hundred steps are kept', () => {
  const history = edited(...Array.from({ length: 250 }, (_, i): [string] => [`${i}`]));
  expect(history.past).toHaveLength(200);
  expect(history.past.at(-1)).toBe('248');
});

test('what is filled in is no step, and no edit of a value as saved', () => {
  const filled = withFill(NO_HISTORY as History<string>, SAVED, (value) => `${value}+`);
  expect(filled).toMatchObject({ past: [], shown: 'saved+', filled: 'saved+' });
  // A second fill is not an edit either.
  const again = withFill(filled, SAVED, (value) => `${value}+`);
  expect(again).toMatchObject({ past: [], shown: 'saved++', filled: 'saved++' });
  expect(withFill(again, SAVED, (value) => value)).toBe(again);
  expect(isAsSaved(again)).toBe(true);
});

test('undone, or reverted, to what was filled in, a value is as saved', () => {
  const filled = withFill(NO_HISTORY as History<string>, SAVED, (value) => `${value}+`);
  const edit = withEdit(filled, SAVED, 'a', { gesture: 1, at: 0 });
  expect(isAsSaved(edit)).toBe(false);
  for (const back of [undone(edit, SAVED), reverted(edit)]) {
    expect(back.shown).toBe('saved+');
    expect(isAsSaved(back)).toBe(true);
    expect(reverted(back)).toBe(back);
  }
});

test('what is filled in after an edit is undone with it, and goes on with its gesture', () => {
  const history = withFill(edited(['a', 1, 0]), SAVED, (value) => `${value}+`);
  expect(history).toMatchObject({ shown: 'a+', filled: null });
  expect(allUndone(history)).toEqual([SAVED]);
  const next = withEdit(history, SAVED, 'b', { gesture: 1, at: 10 });
  expect(allUndone(next)).toEqual([SAVED]);
});

test('a value saved is as saved, with what the save added, and its steps are still undone', () => {
  const history = withSaved(edited(['a'], ['b']), 'b', 'b+');
  expect(history.shown).toBe('b+');
  expect(isAsSaved(history)).toBe(true);
  const back = undone(history, 'b+');
  expect(back).toMatchObject({ shown: 'a', future: ['b+'] });
  expect(isAsSaved(back)).toBe(false);
  // An edit after the save is a new step, even in the same gesture.
  const next = withEdit(withSaved(edited(['a', 1, 0]), 'a', 'a'), 'a', 'b', { gesture: 1, at: 10 });
  expect(next.past).toEqual([SAVED, 'a']);
});

test('a value edited while it was saved stays as edited', () => {
  const history = withSaved(edited(['a'], ['b']), 'a', 'a');
  expect(history.shown).toBe('b');
  expect(isAsSaved(history)).toBe(false);
  expect(reverted(history).shown).toBe('a');
});

test('what is shown as saved follows what is saved, and edits stay', () => {
  const isSame = (a: string, b: string) => a.replace('+', '') === b.replace('+', '');
  const filled = withFill(NO_HISTORY as History<string>, SAVED, (value) => `${value}+`);
  expect(followed(filled, 'other', isSame)).toMatchObject({ shown: null, filled: null });
  expect(followed(edited(['a']), 'other', isSame).shown).toBe('a');
  // The value read again after a save is the same value: the history stays.
  expect(followed(filled, SAVED, isSame)).toBe(filled);
});

test('a screen that opens with edits undoes them in one step', () => {
  const history = begunWith(SAVED, 'edited');
  expect(isAsSaved(history)).toBe(false);
  expect(allUndone(history)).toEqual([SAVED]);
  expect(begunWith<string>(SAVED, null)).toBe(NO_HISTORY);
});
