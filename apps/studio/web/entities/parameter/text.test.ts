import { expect, test } from 'vitest';
import { settingText, valuesText, withUnit } from './text';

test('several values are the first and the last, but where they are all the same', () => {
  expect(valuesText([12.3456])).toBe('12.35');
  expect(valuesText([5, 5, 5])).toBe('5');
  expect(valuesText([-1.5, 2, 30.25])).toBe('−1.5 … 30.3');
  expect(valuesText([])).toBe('—');
});

test('a setting says its values, or what sets them', () => {
  expect(settingText({ kind: 'fixed', values: [3] })).toBe('3');
  expect(settingText({ kind: 'tied', expression: 'disk_posa' })).toBe('= disk_posa');
  expect(settingText({ kind: 'other' })).toBe('set in its params');
});

test('a unit stands apart, but one of a sign', () => {
  expect(withUnit('40', { unit: 'deg' })).toBe('40°');
  expect(withUnit('150', { unit: 'km/s' })).toBe('150 km/s');
});
