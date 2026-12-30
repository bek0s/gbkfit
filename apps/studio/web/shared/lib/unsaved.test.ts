import { beforeEach, expect, test, vi } from 'vitest';
import { addLoss, forgetLosses, losses, wouldLose, type Refused } from './unsaved';

const REFUSED: Refused = { kind: 'refused', label: '', message: '', element: { current: null } };

beforeEach(() => {
  vi.stubGlobal('window', new EventTarget());
  forgetLosses();
});

// Whether the browser would ask the user before it closes the page
const isAsked = () => !window.dispatchEvent(new Event('beforeunload', { cancelable: true }));

test('leaving loses what is not saved, until each part has saved it', () => {
  const [saved, savedToo] = [addLoss({ kind: 'edits' }), addLoss({ kind: 'edits' })];
  saved();
  expect([wouldLose(), isAsked()]).toEqual([true, true]);
  savedToo();
  expect([wouldLose(), isAsked()]).toEqual([false, false]);
});

test('what takes the edits with it loses only the numbers that no field took', () => {
  addLoss({ kind: 'edits' });
  expect(wouldLose(true)).toBe(false);
  const taken = addLoss(REFUSED);
  expect(wouldLose(true)).toBe(true);
  taken();
  expect([wouldLose(true), wouldLose()]).toEqual([false, true]);
});

test('once the user leaves, nothing is asked again', () => {
  const saved = addLoss({ kind: 'edits' });
  forgetLosses();
  expect([wouldLose(), isAsked()]).toEqual([false, false]);
  addLoss(REFUSED);
  saved();
  expect(losses.get()).toEqual([REFUSED]);
});
