import { expect, test } from 'vitest';
import type { Param } from '@/entities/parameter/params';
import { withPasted } from './pastedProperty';

const rings = { name: 'disk_vt', size: 3, default: null } as Param;

test('a column of values goes to each, but where it has none', () => {
  expect(withPasted(rings, [10, 20, 30], 'value', [11, undefined, 31])).toEqual({
    property: [11, 20, 31],
  });
});

test('a column of a limit is of the free values alone', () => {
  const free = [{ value: 10 }, { value: 20 }, 30];
  expect(withPasted(rings, free, 'max', [15, 25, undefined])).toEqual({
    property: [{ value: 10, max: 15 }, { value: 20, max: 25 }, 30],
  });
  expect(withPasted(rings, free, 'max', [15, 25, 35])).toEqual({
    refused: 'Some of them are fixed: they have no max',
  });
});
