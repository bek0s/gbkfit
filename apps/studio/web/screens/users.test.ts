import { expect, it } from 'vitest';
import { areSeveral, usersOf } from './users';

const block = (path: string) => {
  const [folder, name] = path.split('/');
  return { folder, name };
};
const link = (source: string, target: string) => ({ source: block(source), target: block(target) });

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

it('the users of a block are what names it, and what names these', () => {
  expect(usersOf([block('psfs/beam')], LINKS)).toEqual([
    block('observations/cube'),
    block('setups/one'),
    block('setups/two'),
  ]);
  expect(usersOf([block('galaxies/disk'), block('params/disk')], LINKS)).toEqual([
    block('setups/one'),
    block('setups/two'),
  ]);
  expect(usersOf([block('setups/one')], LINKS)).toEqual([]);
});

it('a block is shared by several of a kind', () => {
  expect(areSeveral(usersOf([block('psfs/beam')], LINKS))).toBe(true);
  expect(areSeveral(usersOf([block('psfs/wide')], LINKS))).toBe(false);
  expect(areSeveral([])).toBe(false);
});
