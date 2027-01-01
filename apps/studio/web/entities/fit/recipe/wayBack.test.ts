import { expect, test } from 'vitest';
import type { SetupParam } from '../groups';
import { wayBackOf } from './wayBack';

const param = (changes: Partial<SetupParam>) =>
  ({
    name: 'disk_incl',
    size: 1,
    default: 45,
    solve: null,
    owner: ['galaxies', 0],
    ...changes,
  }) as SetupParam;

test("a fit's own value goes back to that of its galaxy", () => {
  const free = { value: 50, min: 0, max: 90 };
  expect(wayBackOf(param({}), 30, free)).toEqual({ to: 'piece', property: free });
  expect(wayBackOf(param({}), undefined, free)).toBeNull();
});

test('a value that no galaxy gives goes back to its default, as free as it was', () => {
  expect(wayBackOf(param({}), 30, undefined)).toEqual({ to: 'default', property: 45 });
  expect(wayBackOf(param({}), undefined, undefined)).toEqual({ to: 'default', property: 45 });
  expect(wayBackOf(param({}), 'halo_incl', undefined)).toEqual({ to: 'default', property: 45 });
  expect(wayBackOf(param({}), { value: 30, min: 0, max: 90 }, undefined)).toEqual({
    to: 'default',
    property: { value: 45, min: 0, max: 90 },
  });
});

test('there is nothing to go back to from the default, or where there is none', () => {
  expect(wayBackOf(param({}), 45, undefined)).toBeNull();
  expect(wayBackOf(param({}), { min: 0, value: 45, max: 90 }, undefined)).toBeNull();
  expect(wayBackOf(param({ default: null }), 30, undefined)).toBeNull();
});

test('a brightness that the fit solves from the data goes back to a value', () => {
  const solve = { type: 'gauss', mean: 1, std: 0.5 };
  const light = param({ solve });
  expect(wayBackOf(light, { solve }, 30)).toEqual({ to: 'piece', property: 30 });
  expect(wayBackOf(light, { solve }, undefined)).toEqual({ to: 'default', property: 45 });
});

test('a value that is solved from the data by default stays so', () => {
  const solved = param({ solve: { bounds: [0, 1] }, is_solved_by_default: true });
  expect(wayBackOf(solved, { solve: { bounds: [0, 1] } }, 2)).toBeNull();
  expect(wayBackOf(solved, 3, undefined)).toEqual({ to: 'default', property: 45 });
});
