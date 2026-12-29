import { expect, test } from 'vitest';
import { placeText } from './problems';

test('a problem is said to be at the field that shows it, and at what it is of in there', () => {
  const field = { path: ['components', 1], label: 'Disk' };
  expect(placeText(['components', 1], field)).toBe('Disk');
  expect(placeText(['components', 1, 'rnodes'], field)).toBe('Disk › rnodes');
  expect(placeText(['components', 1, 'vptraits', 0, 'vt'], field)).toBe('Disk › vptraits #1 › vt');
});

test('a problem that no field shows is said to be at its path', () => {
  expect(placeText(['params', 'properties', 'disk_incl', 'min'], null)).toBe(
    'params › disk_incl › min',
  );
});
