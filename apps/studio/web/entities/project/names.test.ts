import { expect, test } from 'vitest';
import { blockNameOf } from './names';

test('the name of a block is one that parameters take', () => {
  expect(blockNameOf('noise model')).toBe('noise_model');
  expect(blockNameOf('sub/disk')).toBe('disk');
  expect(blockNameOf('3c273')).toBe('_3c273');
  // The names of the parameters of a mass begin so
  expect(blockNameOf('mass')).toBe('galaxy');
});
