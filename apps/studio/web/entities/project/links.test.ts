import { expect, it } from 'vitest';
import { areSeveral, usersOf } from './links';

const piece = (path: string) => {
  const [folder, name] = path.split('/');
  return { folder, name };
};
const link = (source: string, target: string) => ({ source: piece(source), target: piece(target) });

const LINKS = [
  link('observations/cube', 'psfs/beam'),
  link('observations/map', 'psfs/wide'),
  link('setups/one', 'galaxies/disk'),
  link('setups/one', 'params/disk'),
  link('setups/one', 'observations/cube'),
  link('setups/two', 'galaxies/disk'),
  link('setups/two', 'observations/cube'),
  link('setups/three', 'observations/map'),
];

it('the users of a piece are what names it, and what names these', () => {
  expect(usersOf([piece('psfs/beam')], LINKS)).toEqual([
    piece('observations/cube'),
    piece('setups/one'),
    piece('setups/two'),
  ]);
  expect(usersOf([piece('galaxies/disk'), piece('params/disk')], LINKS)).toEqual([
    piece('setups/one'),
    piece('setups/two'),
  ]);
  expect(usersOf([piece('setups/one')], LINKS)).toEqual([]);
});

it('a piece is shared by several of a kind', () => {
  expect(areSeveral(usersOf([piece('psfs/beam')], LINKS))).toBe(true);
  expect(areSeveral(usersOf([piece('psfs/wide')], LINKS))).toBe(false);
  expect(areSeveral([])).toBe(false);
});
