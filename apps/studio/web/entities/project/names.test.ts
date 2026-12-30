import { expect, test } from 'vitest';
import { pieceNameOf } from './names';

test('the name of a piece is one that parameters take', () => {
  expect(pieceNameOf('noise model')).toBe('noise_model');
  expect(pieceNameOf('sub/disk')).toBe('disk');
  expect(pieceNameOf('3c273')).toBe('_3c273');
  // The names of the parameters of a mass begin with mass
  expect(pieceNameOf('mass')).toBe('galaxy');
});
