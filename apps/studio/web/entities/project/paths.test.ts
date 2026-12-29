import { expect, test } from 'vitest';
import { inProject, inWorkspace } from './paths';

test('a file outside of the workspace has one path', () => {
  expect(inWorkspace('data/cube.fits', 'study')).toBe('study/data/cube.fits');
  for (const path of ['/disk/cube.fits', '~/cube.fits']) {
    expect(inWorkspace(path, 'study')).toBe(path);
    expect(inProject(path, 'study')).toBe(path);
  }
});
