import { expect, test } from 'vitest';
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

const SAVED = 'saved';

// Edits one after another, each of a gesture of its own unless it is given
// (gesture, ms)
const edited = (...edits: [value: string, gesture?: number, at?: number][]) =>
  edits.reduce<History<string>>(
    (history, [value, gesture, at = 0], i) =>
      withEdit(history, SAVED, value, { gesture: gesture ?? 100 + i, at }),
    NO_HISTORY,
  );

// What is shown at each undo, to the first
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
  // (nothing before the first, nor after the last)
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
  // (nor as it is filled in again)
  const again = withFill(filled, SAVED, (value) => `${value}+`);
  expect(again).toMatchObject({ past: [], shown: 'saved++', filled: 'saved++' });
  expect(withFill(again, SAVED, (value) => value)).toBe(again);
});

test('what is filled in after an edit is undone with it, and goes on with its gesture', () => {
  const history = withFill(edited(['a', 1, 0]), SAVED, (value) => `${value}+`);
  expect(history).toMatchObject({ shown: 'a+', filled: null });
  expect(allUndone(history)).toEqual([SAVED]);
  const next = withEdit(history, SAVED, 'b', { gesture: 1, at: 10 });
  expect(allUndone(next)).toEqual([SAVED]);
});

test('a value saved is shown as saved, and the steps to it are still undone', () => {
  const history = settled(edited(['a'], ['b']), 'b');
  expect(history.shown).toBe(null);
  expect(undone(history, 'b')).toMatchObject({ shown: 'a', future: ['b'] });
  // (an edit after the save is a step, also of the same gesture)
  const next = withEdit(settled(edited(['a', 1, 0]), 'a'), 'a', 'b', { gesture: 1, at: 10 });
  expect(next.past).toEqual([SAVED, 'a']);
});

test('a value edited while it was saved stays as edited', () => {
  expect(settled(edited(['a'], ['b']), 'a').shown).toBe('b');
});
