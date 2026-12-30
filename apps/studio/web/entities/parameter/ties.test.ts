import { expect, test } from 'vitest';
import type { Path } from '@/shared/lib/options';
import { tieChoices, tiedValues, withTiesRenamed } from './ties';
import { param } from './testParam';

test('a parameter is tied to the same one of other components', () => {
  const names = (list: { name: string }[]) => list.map((p) => p.name);
  const angle = (name: string, owner: Path, title: string, size = 1) =>
    param(name, owner, size, { title, unit: 'deg' });
  const posa = angle('gas_posa', ['components', 0], 'Position angle');
  const incl = angle('gas_incl', ['components', 0], 'Inclination');
  const other = angle('stars_posa', ['components', 1], 'Position angle');
  const rings = angle('dust_posa', ['components', 2], 'Position angle', 3);
  const params = [posa, incl, other, rings];
  expect(names(tieChoices(posa, params, {}))).toEqual(['stars_posa']);
  expect(names(tieChoices(rings, params, {}))).toEqual(['gas_posa', 'stars_posa']);
  expect(names(tieChoices(incl, params, {}))).toEqual([]);
  // Two traits of one component, and a trait of another galaxy of the fit. The parameters have no
  // titles, so the ends of their names are compared.
  const speeds = [
    param('gas_vpt0_vt', ['galaxies', 0, 'components', 0, 'vptraits', 0]),
    param('gas_vpt1_vt', ['galaxies', 0, 'components', 0, 'vptraits', 1]),
    param('g2_gas_vpt0_vt', ['galaxies', 1, 'components', 0, 'vptraits', 0]),
  ];
  expect(names(tieChoices(speeds[0], speeds, {}))).toEqual(['g2_gas_vpt0_vt']);
});

test('a parameter is never tied in a circle, nor to one solved', () => {
  const names = (list: { name: string }[]) => list.map((p) => p.name);
  const [a, b, c, rings] = ['a', 'b', 'c', 'rings'].map((name, i) =>
    param(name, ['components', i], name === 'rings' ? 3 : 1, { title: 'Speed' }),
  );
  const params = [a, b, c, rings];
  expect(names(tieChoices(a, params, {}))).toEqual(['b', 'c']);
  // A parameter can follow another one through a third, by an expression or by an element of a list
  expect(names(tieChoices(a, params, { b: 'a', c: '2 * b' }))).toEqual([]);
  expect(names(tieChoices(a, params, { b: 'np.sin(a)' }))).toEqual(['c']);
  expect(names(tieChoices(a, params, { rings: [1, 'a', 2], b: 'rings[0]' }))).toEqual(['c']);
  expect(names(tieChoices(c, params, { b: 'a' }))).toEqual(['a', 'b']);
  expect(names(tieChoices(c, params, { b: { solve: { type: 'gauss' } } }))).toEqual(['a']);
});

test('a tie has the values of the other', () => {
  const params = [param('a', []), param('b', [], 3), param('c', []), param('d', [])];
  const properties = { a: 5, b: [1, 2, 3], c: 'b[1]', d: 'c' };
  expect(tiedValues('a', properties, params)).toEqual([5]);
  expect(tiedValues('b', properties, params)).toEqual([1, 2, 3]);
  expect(tiedValues(' b[2] ', properties, params)).toEqual([3]);
  expect(tiedValues('b[3]', properties, params)).toEqual([]);
  expect(tiedValues('d', properties, params)).toEqual([2]);
  expect(tiedValues('2 * a', properties, params)).toEqual([]);
  expect(tiedValues('c', { c: 'd', d: 'c' }, params)).toEqual([]);
});

test('the names in a tie are renamed whole, in one of an element too', () => {
  const renamed = (name: string) => (name === 'a' ? 'b' : name);
  expect(withTiesRenamed('np.sin(a) + a_x * a[2]', renamed)).toBe('np.sin(b) + a_x * b[2]');
  expect(withTiesRenamed([1, 'a', { value: 2 }], renamed)).toEqual([1, 'b', { value: 2 }]);
  expect(withTiesRenamed({ value: 1, min: 0 }, renamed)).toEqual({ value: 1, min: 0 });
});
