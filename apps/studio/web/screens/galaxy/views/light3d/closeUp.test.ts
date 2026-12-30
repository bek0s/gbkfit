import { expect, test } from 'vitest';
import type { Vector } from '@/shared/api/contract';
import { BLEND, partOf } from './closeUp';

// A galaxy that is face-on already, and one that is seen from its side
const FACE_ON: [Vector, Vector, Vector] = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];
const EDGE_ON: [Vector, Vector, Vector] = [
  [1, 0, 0],
  [0, 0, 1],
  [0, -1, 0],
];

test('a view that shows the whole field has no part', () => {
  const light = { face_on: FACE_ON, field_width: 40 };
  expect(partOf({ centre: [0, 0, 0], radius: 0.6 }, light)).toBeNull();
  expect(partOf({ centre: [0.2, 0, 0], radius: 0.5 }, light)).toBeNull();
});

test('a part holds the view, with a margin where it blends', () => {
  const view = { centre: [0.1, 0.2, 0.3] as Vector, radius: 0.1 };
  const part = partOf(view, { face_on: FACE_ON, field_width: 40 })!;
  // The third axis of the view points towards us, and that of the sky away from us
  const middle = part.low.map((low, i) => (low + part.high[i]) / 2);
  [4, 8, -12].forEach((at, i) => expect(middle[i]).toBeCloseTo(at));
  const width = part.high[0] - part.low[0];
  expect(width * (0.5 - BLEND)).toBeCloseTo(4);
});

test('the centre of a part is turned back to the sky', () => {
  const view = { centre: [0.1, 0.2, 0.3] as Vector, radius: 0.1 };
  const part = partOf(view, { face_on: EDGE_ON, field_width: 10 })!;
  const middle = part.low.map((low, i) => (low + part.high[i]) / 2);
  [1, 3, 2].forEach((at, i) => expect(middle[i]).toBeCloseTo(at));
});
