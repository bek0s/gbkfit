import { expect, test } from 'vitest';
import { forRender, lackingOf, settingOf, withDefaults, withValues } from './setting';
import { param } from './testParam';

test('a property is a setting of the values of its parameter', () => {
  const p = param('a', [], 3);
  expect(settingOf({}, p)).toEqual({ kind: 'fixed', values: [1] });
  expect(settingOf({ a: 2 }, p)).toEqual({ kind: 'fixed', values: [2] });
  expect(settingOf({ a: [1, 2, 3] }, p)).toEqual({ kind: 'fixed', values: [1, 2, 3] });
  expect(settingOf({ a: { value: 2, min: 0, max: 5 } }, p)).toEqual({
    kind: 'free',
    values: [2],
    held: 0,
  });
  expect(settingOf({ a: { min: 0, max: 5 } }, p)).toEqual({ kind: 'free', values: [], held: 0 });
  expect(settingOf({ a: { '*value': [1, 2, 3], min: 0, max: 5 } }, p)).toEqual({
    kind: 'free',
    values: [1, 2, 3],
    held: 0,
  });
  expect(settingOf({ a: [1, { value: 2, min: 0 }, 3] }, p)).toEqual({
    kind: 'free',
    values: [1, 2, 3],
    held: 2,
  });
  expect(settingOf({ a: [1, 'b', 3] }, p)).toEqual({ kind: 'other' });
  expect(settingOf({ a: 'b * 2' }, p)).toEqual({ kind: 'tied', expression: 'b * 2' });
  expect(settingOf({ 'a[0]': 2 }, p)).toEqual({ kind: 'other' });
  expect(settingOf({ a: { solve: 'b' } }, p)).toEqual({ kind: 'other' });
  expect(settingOf({ a: { solve: { type: 'gauss', mean: 1 } } }, p)).toEqual({
    kind: 'solved',
    solve: { type: 'gauss', mean: 1 },
  });
});

test('the parameters that no property sets have their defaults', () => {
  const params = [
    param('a', []),
    param('b', [], 3),
    param('c', []),
    param('d', [], 1, { default: null }),
  ];
  expect(withDefaults({ a: 0, 'b[0]': 2 }, params)).toEqual({ a: 0, 'b[0]': 2, c: 1 });
  expect(lackingOf({ a: 0, 'b[0]': 2 }, params)).toBe(1);
});

test('values are written in the form of their property', () => {
  const p = param('a', [], 3);
  expect(withValues(undefined, p, [2, 2, 2])).toBe(2);
  expect(withValues(undefined, p, [1, 2, 3])).toEqual([1, 2, 3]);
  expect(withValues({ value: 1, min: 0, max: 5 }, p, [1, 2, 3])).toEqual({
    '*value': [1, 2, 3],
    min: 0,
    max: 5,
  });
  expect(withValues({ '*value': [1, 2, 3], min: 0 }, p, [4, 4, 4])).toEqual({ value: 4, min: 0 });
  // The limits of a free parameter stay, even if the value is outside of them
  expect(withValues({ value: 120, min: 100, max: 160 }, param('b', []), [1])).toEqual({
    value: 1,
    min: 100,
    max: 160,
  });
});

test('a render has the properties of the parameters alone', () => {
  const params = [param('a', [], 3), param('b', [])];
  expect(forRender({ a: [1, 2], b: 2, c: 3, 'a[0]': 1, 'b[0]': 1 }, params)).toEqual({
    a: [1, 1.5, 2],
    b: 2,
    'a[0]': 1,
  });
  // A free parameter has its value, even if the value is outside its limits
  expect(
    forRender({ a: { '*value': [1, 2, 3], min: 5 }, b: { value: 2, min: 3 } }, params),
  ).toEqual({ a: [1, 2, 3], b: 2 });
  expect(forRender({ b: { min: 3 } }, params)).toEqual({});
});
