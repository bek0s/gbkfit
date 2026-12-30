import { expect, test } from 'vitest';
import {
  elementsOf,
  freeOption,
  propertyOf,
  SEVERAL,
  withFreedom,
  withFreeOption,
  withValue,
} from './elements';
import { withValues } from './setting';
import { param } from './testParam';

test('the elements of a property, and the property of elements', () => {
  const p = param('a', [], 3);
  expect(elementsOf(undefined, p)).toEqual([1, 1, 1]);
  expect(elementsOf({ '*value': [1, 2, 3], min: 0 }, p)).toEqual([
    { value: 1, min: 0 },
    { value: 2, min: 0 },
    { value: 3, min: 0 },
  ]);
  expect(elementsOf([1, { value: 2 }, 3], p)).toEqual([1, { value: 2 }, 3]);
  expect(elementsOf('b', p)).toBeNull();
  expect(elementsOf({ solve: { type: 'gauss' } }, p)).toBeNull();
  // What the elements share is written once
  expect(propertyOf([2, 2, 2])).toBe(2);
  expect(propertyOf([1, 2, 3])).toEqual([1, 2, 3]);
  expect(
    propertyOf([
      { value: 1, min: 0 },
      { value: 2, min: 0 },
    ]),
  ).toEqual({ '*value': [1, 2], min: 0 });
  expect(propertyOf([{ value: 1, min: 0 }, { value: 2 }])).toEqual([
    { value: 1, min: 0 },
    { value: 2 },
  ]);
  expect(propertyOf([1, { value: 2 }])).toEqual([1, { value: 2 }]);
  expect(withValue({ value: 1, min: 0 }, 5)).toEqual({ value: 5, min: 0 });
  expect(withValues([1, { value: 2, min: 0 }, 3], p, [4, 5, 6])).toEqual([
    4,
    { value: 5, min: 0 },
    6,
  ]);
});

test('a parameter is freed at its values, without limits of its own', () => {
  const [a, b] = [param('a', [], 3), param('b', [])];
  expect(withFreedom(2, b, true)).toEqual({ value: 2 });
  expect(withFreedom({ value: 2, min: 0 }, b, false)).toBe(2);
  expect(withFreedom(undefined, b, false)).toBe(1);
  expect(withFreedom([1, 2, 3], a, true)).toEqual({ '*value': [1, 2, 3] });
  expect(withFreedom({ '*value': [1, 2, 3], min: 0 }, a, false)).toEqual([1, 2, 3]);
  // Only one element is freed. It gets the options that the free elements share.
  const some = [{ value: 1, min: 0, max: 5 }, { value: 2, min: 0, max: 6 }, 3];
  expect(withFreedom([1, 2, 3], a, true, 1)).toEqual([1, { value: 2 }, 3]);
  expect(withFreedom(some, a, true, 2)).toEqual([...some.slice(0, 2), { min: 0, value: 3 }]);
  expect(withFreedom({ '*value': [1, 2, 3], min: 0 }, a, false, 0)).toEqual([
    1,
    { value: 2, min: 0 },
    { value: 3, min: 0 },
  ]);
});

test('an option of free elements is one for all of them, or several', () => {
  const each = [
    { value: 1, min: 0 },
    { value: 2, min: 1 },
  ];
  expect(freeOption({ value: 1, min: 0 }, 'min')).toBe(0);
  expect(freeOption({ value: 1 }, 'min')).toBeUndefined();
  expect(freeOption(2, 'min')).toBeUndefined();
  expect(freeOption({ value: 1, '*min': [0, 1] }, 'min')).toBe(SEVERAL);
  expect(freeOption({ value: 1, '*min': [1, 1] }, 'min')).toBe(1);
  expect(freeOption(each, 'min')).toBe(SEVERAL);
  // Fixed elements do not count, as they have no such option
  expect(freeOption([3, { value: 1, min: 0 }], 'min')).toBe(0);
  expect(withFreeOption({ value: 1, '*min': [0, 1] }, 'min', 3)).toEqual({ value: 1, min: 3 });
  expect(withFreeOption({ value: 1, min: 0 }, 'min', undefined)).toEqual({ value: 1 });
  expect(withFreeOption(each, 'min', 0)).toEqual([
    { value: 1, min: 0 },
    { value: 2, min: 0 },
  ]);
});
