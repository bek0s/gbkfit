import { expect, test } from 'vitest';
import { freeName } from './names';

test('a name is that of another, as parameters take it, and not one taken', () => {
  expect(freeName('noise model', [])).toBe('noise_model');
  expect(freeName('sub/disk', ['disk', 'disk2'])).toBe('disk3');
  expect(freeName('3c273', [])).toBe('_3c273');
  expect(freeName('lvhis014', ['lvhis014', 'lvhis014_2'])).toBe('lvhis014_3');
  // (the names of the parameters of a mass begin so)
  expect(freeName('mass', [])).toBe('galaxy');
});
