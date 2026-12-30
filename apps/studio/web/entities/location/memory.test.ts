import { expect, test } from 'vitest';
import {
  blockNow,
  NOTHING,
  projectNow,
  withBlockMoved,
  withoutBlock,
  withProjectMoved,
  withProjectsOf,
  withShown,
} from './memory';
import type { Block } from '@/entities/project/blockKinds';
import type { Screen } from './navigation';

const DISK: Screen = { kind: 'block', folder: 'galaxies', name: 'disk' };
const BULGE: Screen = { kind: 'block', folder: 'galaxies', name: 'bulge' };
const FIT: Screen = { kind: 'block', folder: 'setups', name: 'disk', run: 2 };

const shown = (...screens: Screen[]) =>
  screens.reduce(
    (memory, screen, i) => withShown(memory, { project: 'study', screen }, `${i}`),
    NOTHING,
  );

test('the block shown last comes first, once, and its section is left at it', () => {
  const memory = shown(DISK, BULGE, FIT, DISK);
  expect(memory.blocks.study).toEqual([
    { screen: DISK, at: '3' },
    { screen: FIT, at: '2' },
    { screen: BULGE, at: '1' },
  ]);
  expect(memory.places.study).toEqual({ galaxies: DISK, fit: FIT });
});

test('a fit that shows another run is one block, at that run', () => {
  const memory = shown(FIT, { ...FIT, run: 3 });
  expect(memory.blocks.study).toEqual([{ screen: { ...FIT, run: 3 }, at: '1' }]);
});

test('a project was opened when it was, not as each of its screens is shown', () => {
  const memory = shown(DISK, BULGE);
  expect(memory.projects).toEqual([{ path: 'study', at: '0' }]);
  const closed = withShown(memory, { project: null, screen: { kind: 'home' } }, '2');
  expect(closed).toMatchObject({ project: null, projects: memory.projects });
  const again = withShown(closed, { project: 'study', screen: { kind: 'home' } }, '3');
  expect(again.projects).toEqual([{ path: 'study', at: '3' }]);
});

test('forty blocks are remembered', () => {
  const screens = Array.from({ length: 50 }, (_, i): Screen => ({ ...DISK, name: `${i}` }));
  const { blocks } = shown(...screens);
  expect(blocks.study).toHaveLength(40);
  expect(blocks.study[0].screen).toEqual(screens[49]);
});

test('a block renamed is remembered by its new name, and found by its old one', () => {
  const memory = withBlockMoved(
    shown(DISK, { ...FIT, name: 'hi' }, BULGE, { ...FIT, name: 'co' }),
    'study',
    { folder: 'setups', name: 'co' },
    'co2',
  );
  expect(memory.blocks.study[0].screen).toEqual({ ...FIT, name: 'co2' });
  expect(memory.blocks.study).toHaveLength(4);
  expect(memory.places.study).toEqual({ galaxies: BULGE, fit: { ...FIT, name: 'co2' } });
  const block: Block = { folder: 'setups', name: 'co' };
  expect(blockNow(memory, 'study', block, ['hi', 'co2'])).toBe('co2');
  // (of a block of another folder, or project, it says nothing)
  expect(blockNow(memory, 'study', { ...block, folder: 'galaxies' }, ['co2'])).toBe(null);
  expect(blockNow(memory, 'other', block, ['co2'])).toBe(null);
});

test('a block deleted is forgotten, and its section opens at its overview', () => {
  const memory = withBlockMoved(
    shown(DISK, FIT),
    'study',
    { folder: 'galaxies', name: 'disk' },
    null,
  );
  expect(memory.blocks.study).toEqual([{ screen: FIT, at: '1' }]);
  expect(memory.places.study).toEqual({ fit: FIT });
});

test('a block taken off the list keeps the place of its section', () => {
  const memory = withoutBlock(shown(DISK, FIT), 'study', DISK);
  expect(memory.blocks.study).toEqual([{ screen: FIT, at: '1' }]);
  expect(memory.places.study?.galaxies).toEqual(DISK);
});

test('what is remembered of a project follows it as it is renamed', () => {
  const renamed = withBlockMoved(
    shown(DISK),
    'study',
    { folder: 'galaxies', name: 'disk' },
    'thin',
  );
  const memory = withProjectMoved(renamed, 'study', 'paper');
  expect(memory.projects).toEqual([{ path: 'paper', at: '0' }]);
  expect(memory.blocks).toEqual({ paper: [{ screen: { ...DISK, name: 'thin' }, at: '0' }] });
  expect(projectNow(memory, 'study', ['paper'])).toBe('paper');
  expect(blockNow(memory, 'paper', { folder: 'galaxies', name: 'disk' }, ['thin'])).toBe('thin');
});

test('nothing is remembered of a project deleted, or gone from the workspace', () => {
  const memory = shown(DISK);
  expect(withProjectMoved(memory, 'study', null)).toMatchObject({
    projects: [],
    blocks: {},
    places: {},
  });
  expect(withProjectsOf(memory, ['other']).projects).toEqual([]);
  expect(withProjectsOf(memory, ['study'])).toBe(memory);
});

test('a name is followed through its renames', () => {
  const memory = ['b', 'c'].reduce(
    ({ last, now }, to) => ({ last: to, now: withProjectMoved(now, last, to) }),
    { last: 'a', now: NOTHING },
  ).now;
  expect(projectNow(memory, 'a', ['c', 'd'])).toBe('c');
  // (a new one of an old name is itself)
  expect(projectNow(memory, 'b', ['b', 'c'])).toBe('b');
  expect(projectNow(withProjectMoved(memory, 'c', 'a'), 'b', ['d'])).toBe(null);
  expect(projectNow(memory, 'd', ['c'])).toBe(null);
});
