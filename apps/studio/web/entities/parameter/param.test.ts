import { expect, test } from 'vitest';
import { keyName } from './param';

test('keys name their parameters', () => {
  expect(keyName('disk_posa')).toBe('disk_posa');
  expect(keyName('disk_posa[0:3]')).toBe('disk_posa');
});
