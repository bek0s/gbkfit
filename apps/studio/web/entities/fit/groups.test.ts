import { expect, test } from 'vitest';
import { resultValue } from '@/entities/run/testValues';
import type { Path } from '@/shared/lib/options';
import {
  asParam,
  paramCountsText,
  groupsOf,
  radiiOf,
  valueGroups,
  type SetupParam,
} from './groups';

const param = (name: string, owner: Path, more: Partial<SetupParam> = {}) =>
  ({ name, owner, item: '', size: 1, properties: {}, ...more }) as SetupParam;

const west = {
  name: 'west',
  components: [{ type: 'thin_disk', name: 'gas', rnodes: [0, 5, 10] }],
  mass: [{ type: 'halo', name: 'dark' }],
};
const lens = { pieces: [{ type: 'sie', name: 'main' }] };

const titlesOf = (params: SetupParam[], setup: Record<string, unknown>) =>
  groupsOf(params, setup, { galaxies: [west, null], lenses: [lens] }, undefined).map(
    ({ title, params: own }) => [title, own.map(({ name }) => name)],
  );

test('parameters are listed by what makes them, in the order of the first of each', () => {
  const params = [
    param('gas_incl', ['galaxies', 0, 'components', 0]),
    param('distance', ['galaxies', 0, 'distance']),
    param('gas_posa', ['galaxies', 0, 'components', 0]),
    param('dark_c', ['galaxies', 0, 'mass', 0]),
    param('main_q', ['lenses', 0, 'pieces', 0], { item: 'cluster' }),
    param('dx', ['observations', 0], { item: 'hi' }),
  ];
  expect(titlesOf(params, { galaxies: 'west' })).toEqual([
    ['gas', ['gas_incl', 'gas_posa']],
    ['galaxy', ['distance']],
    ['mass · dark', ['dark_c']],
    ['cluster · main', ['main_q']],
    ['hi', ['dx']],
  ]);
});

test('those of several galaxies say which, also before it is read', () => {
  const params = [
    param('west_gas_incl', ['galaxies', 0, 'components', 0]),
    param('east_distance', ['galaxies', 1, 'distance']),
  ];
  const setup = { galaxies: ['west', { name: 'far', use: 'east' }] };
  expect(titlesOf(params, setup).map(([title]) => title)).toEqual([
    'galaxy 1 · gas',
    'far · galaxy',
  ]);
});

test('the values of a run without a title are in no group', () => {
  const values = [
    resultValue('gas_incl', 40, { title: 'Inclination', owner: ['galaxies', 0, 'components', 0] }),
    resultValue('mass_total', 1e10),
  ];
  const groups = valueGroups(values, { galaxies: [west] }, undefined);
  expect(groups.map(({ title, params }) => [title, params.length])).toEqual([['gas', 1]]);
  expect(valueGroups(values, null, undefined)).toEqual([]);
});

test('a parameter has the radii of the rings that it has a value for each of', () => {
  const ofGas = (size: number) => param('gas_vel', ['galaxies', 0, 'components', 0], { size });
  expect(radiiOf(ofGas(3), [west])).toEqual([0, 5, 10]);
  expect(radiiOf(ofGas(1), [west])).toBeNull();
  expect(radiiOf(ofGas(4), [west])).toBeNull();
  expect(radiiOf(param('distance', ['galaxies', 0, 'distance'], { size: 3 }), [west])).toBeNull();
});

test('a parameter of a galaxy is owned as in the galaxy alone', () => {
  expect(asParam(param('a', ['galaxies', 1, 'components', 0])).owner).toEqual(['components', 0]);
  expect(asParam(param('dx', ['observations', 0])).owner).toEqual([]);
});

test('the counts tell the values that are fitted from the parameters', () => {
  const params = [param('a', []), param('rings', [], { size: 5 }), param('b', [])];
  const free = { kind: 'free', held: 0 } as const;
  const text = (settings: object[]) => paramCountsText(params, settings as never);
  expect(text([free, { kind: 'fixed' }, { kind: 'fixed' }])).toBe('1 free, 2 fixed');
  expect(text([free, { ...free, held: 2 }, { kind: 'tied' }])).toBe(
    '4 free values (2 parameters), 0 fixed, 1 tied',
  );
});
