import { expect, test } from 'vitest';
import {
  NOTHING,
  pieceNow,
  projectNow,
  withPieceForgotten,
  withPieceMoved,
  withProjectMoved,
  withProjectsOf,
  withShown,
} from './memory';
import type { PieceId } from '@/entities/project/pieceKinds';
import type { Screen } from './navigation';

const DISK: Screen = { kind: 'piece', folder: 'galaxies', name: 'disk' };
const BULGE: Screen = { kind: 'piece', folder: 'galaxies', name: 'bulge' };
const FIT: Screen = { kind: 'piece', folder: 'setups', name: 'disk', run: 2 };

const shown = (...screens: Screen[]) =>
  screens.reduce(
    (memory, screen, i) => withShown(memory, { project: 'study', screen }, `${i}`),
    NOTHING,
  );

test('the piece shown last comes first, once, and its section is left at it', () => {
  const memory = shown(DISK, BULGE, FIT, DISK);
  expect(memory.pieces.study).toEqual([
    { screen: DISK, at: '3' },
    { screen: FIT, at: '2' },
    { screen: BULGE, at: '1' },
  ]);
  expect(memory.places.study).toEqual({ galaxies: DISK, fit: FIT });
});

test('a fit that shows another run is one piece, at that run', () => {
  const memory = shown(FIT, { ...FIT, run: 3 });
  expect(memory.pieces.study).toEqual([{ screen: { ...FIT, run: 3 }, at: '1' }]);
});

test('a project was opened when it was, not as each of its screens is shown', () => {
  const memory = shown(DISK, BULGE);
  expect(memory.projects).toEqual([{ path: 'study', at: '0' }]);
  const closed = withShown(memory, { project: null, screen: { kind: 'home' } }, '2');
  expect(closed).toMatchObject({ project: null, projects: memory.projects });
  const again = withShown(closed, { project: 'study', screen: { kind: 'home' } }, '3');
  expect(again.projects).toEqual([{ path: 'study', at: '3' }]);
});

test('forty pieces are remembered', () => {
  const screens = Array.from({ length: 50 }, (_, i): Screen => ({ ...DISK, name: `${i}` }));
  const { pieces } = shown(...screens);
  expect(pieces.study).toHaveLength(40);
  expect(pieces.study[0].screen).toEqual(screens[49]);
});

test('a piece renamed is remembered by its new name, and found by its old one', () => {
  const memory = withPieceMoved(
    shown(DISK, { ...FIT, name: 'hi' }, BULGE, { ...FIT, name: 'co' }),
    'study',
    { folder: 'setups', name: 'co' },
    'co2',
  );
  expect(memory.pieces.study[0].screen).toEqual({ ...FIT, name: 'co2' });
  expect(memory.pieces.study).toHaveLength(4);
  expect(memory.places.study).toEqual({ galaxies: BULGE, fit: { ...FIT, name: 'co2' } });
  const piece: PieceId = { folder: 'setups', name: 'co' };
  expect(pieceNow(memory, 'study', piece, ['hi', 'co2'])).toBe('co2');
  // Nothing is known about a piece of another folder or of another project
  expect(pieceNow(memory, 'study', { ...piece, folder: 'galaxies' }, ['co2'])).toBe(null);
  expect(pieceNow(memory, 'other', piece, ['co2'])).toBe(null);
});

test('a piece deleted is forgotten, and its section opens at its overview', () => {
  const memory = withPieceMoved(
    shown(DISK, FIT),
    'study',
    { folder: 'galaxies', name: 'disk' },
    null,
  );
  expect(memory.pieces.study).toEqual([{ screen: FIT, at: '1' }]);
  expect(memory.places.study).toEqual({ fit: FIT });
});

test('a piece taken off the list keeps the place of its section', () => {
  const memory = withPieceForgotten(shown(DISK, FIT), 'study', DISK);
  expect(memory.pieces.study).toEqual([{ screen: FIT, at: '1' }]);
  expect(memory.places.study?.galaxies).toEqual(DISK);
});

test('what is remembered of a project follows it as it is renamed', () => {
  const renamed = withPieceMoved(
    shown(DISK),
    'study',
    { folder: 'galaxies', name: 'disk' },
    'thin',
  );
  const memory = withProjectMoved(renamed, 'study', 'paper');
  expect(memory.projects).toEqual([{ path: 'paper', at: '0' }]);
  expect(memory.pieces).toEqual({ paper: [{ screen: { ...DISK, name: 'thin' }, at: '0' }] });
  expect(projectNow(memory, 'study', ['paper'])).toBe('paper');
  expect(pieceNow(memory, 'paper', { folder: 'galaxies', name: 'disk' }, ['thin'])).toBe('thin');
});

test('nothing is remembered of a project deleted, or gone from the workspace', () => {
  const memory = shown(DISK);
  expect(withProjectMoved(memory, 'study', null)).toMatchObject({
    projects: [],
    pieces: {},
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
  // A new project under an old name is found under this name
  expect(projectNow(memory, 'b', ['b', 'c'])).toBe('b');
  expect(projectNow(withProjectMoved(memory, 'c', 'a'), 'b', ['d'])).toBe(null);
  expect(projectNow(memory, 'd', ['c'])).toBe(null);
});
