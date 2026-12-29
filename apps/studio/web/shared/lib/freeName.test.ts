import { expect, test } from 'vitest';
import { freeName } from './freeName';

test('a name is not one of those taken', () => {
  expect(freeName('disk', [])).toBe('disk');
  expect(freeName('disk', ['disk', 'disk2'])).toBe('disk3');
  expect(freeName('lvhis014', ['lvhis014', 'lvhis014_2'])).toBe('lvhis014_3');
});
