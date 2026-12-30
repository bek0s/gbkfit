import { expect, test } from 'vitest';
import { endsText, fitSettingText, priorText, unsetText } from './words';

test('several values are said by their ends', () => {
  expect(endsText([])).toBe('none');
  expect(endsText([12.5, 12.5])).toBe('12.5');
  expect(endsText([10, 80, 120])).toBe('10…120');
});

test('a value that is not set reads as its default, or as needed', () => {
  const param = { default: 3 } as Parameters<typeof unsetText>[0];
  expect(unsetText(param, undefined, false)).toBe('3');
  expect(unsetText(param, { min: 0 }, false)).toBe('none');
  expect(unsetText(param, undefined, true)).toBe('needed');
});

test('a setting is said by what gives the value', () => {
  expect(fitSettingText({ kind: 'tied', expression: '2 * disk_incl' })).toBe('2 * disk_incl');
  expect(fitSettingText({ kind: 'fixed', values: [30] })).toBe('30');
  expect(fitSettingText({ kind: 'other' })).toBe('set in the file');
});

test('a prior is said with its options', () => {
  expect(priorText('Gaussian', { mean: 1, std: 0.1 })).toBe('Gaussian, mean 1, std 0.1');
});
