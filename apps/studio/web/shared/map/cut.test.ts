import { expect, test } from 'vitest';
import type { SkyFrame } from '@/shared/lib/sky';
import { alongCut, angleOf, cutThrough, middleOf, turned, type CutLine } from './cut';
import type { Pixel } from './pixels';

const SQUARE = [11, 11];
const MIDDLE: Pixel = [5, 5];
const EAST_LEFT: SkyFrame = { step: [-2, 2], rpix: MIDDLE, rota: 0 };

const textOf = (line: CutLine) =>
  line.map((end) => end.map((v) => Number(v.toFixed(6))).join(',')).join(' to ');

test('the angle of a cut is from north to east, or on the pixels without a sky', () => {
  const [up, right]: Pixel[] = [
    [0, 4],
    [4, 0],
  ];
  expect(angleOf([[0, 0], up], null)).toBe(0);
  expect(angleOf([right, [0, 0]], null)).toBe(90);
  expect(angleOf([[0, 0], right], EAST_LEFT)).toBe(90);
  expect(angleOf([[0, 0], up], { ...EAST_LEFT, rota: 30 })).toBe(30);
});

test('a cut through a pixel is as far on each side of it, but on the map', () => {
  expect(textOf(cutThrough(SQUARE, null, MIDDLE, 0, 0.2))).toBe('5,2.8 to 5,7.2');
  expect(textOf(cutThrough(SQUARE, null, [5, 9], 0, 0.45))).toBe('5,4.05 to 5,10');
});

test('a cut without a pixel on the map, or without an angle, is through its middle', () => {
  expect(textOf(cutThrough(SQUARE, null, [-3, 5], 90, 0.2))).toBe('7.2,5 to 2.8,5');
  expect(textOf(cutThrough([12, 9], null, [2, 2], null, 0.25))).toBe('3,4 to 8,4');
});

test('a cut turned keeps its middle and its length', () => {
  const across = cutThrough(SQUARE, null, MIDDLE, 90, 0.2);
  const up = turned(SQUARE, null, across, 0);
  expect(textOf(up)).toBe('5,2.8 to 5,7.2');
  expect(middleOf(up)).toEqual(MIDDLE);
});

test('the pixels along a cut are those on the map, from its first end', () => {
  const cut: CutLine = [
    [-1, 2],
    [2, 2],
  ];
  expect(alongCut([4, 4], cut).map(({ t, x, y }) => `${t.toFixed(1)}: ${x},${y}`)).toEqual([
    '-0.5: 0,2',
    '0.5: 1,2',
    '1.5: 2,2',
  ]);
});
