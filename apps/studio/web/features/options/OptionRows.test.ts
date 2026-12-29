import { expect, test } from 'vitest';
import { pairText } from './OptionRows';

test('a pair is one number if both are the same', () => {
  expect(pairText([6, 6])).toBe('6');
  expect(pairText([114, 100])).toBe('114 × 100');
  expect(pairText([2, 2, 1])).toBe('2 × 2 × 1');
  expect(pairText(undefined)).toBe('');
});
