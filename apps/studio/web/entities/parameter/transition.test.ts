import { expect, test } from 'vitest';
import type { Path } from '@/shared/lib/options';
import { transition, withPartsBefore } from './transition';
import { param } from './testParam';

test('the properties follow the parameters of the galaxy', () => {
  const vpt = (i: number): Path => ['components', 0, 'vptraits', i];
  const before = [
    param('d_vpt_vt', vpt(0)),
    param('d_vpt2_vt', vpt(1)),
    param('d_posa', ['components', 0], 3),
  ];
  const after = [param('d_vpt_vt', vpt(0)), param('d_posa', ['components', 0], 5)];
  const radii = { before: () => [0, 1, 2], after: () => [0, 0.5, 1, 1.5, 2] };
  const properties = {
    d_vpt_vt: 100,
    d_vpt2_vt: { value: 50, min: 0 },
    d_posa: [0, 10, 20],
    other: 3,
  };
  // The first trait was removed, so the second one is now the first
  const moved = (owner: Path) =>
    owner.length === 4
      ? owner[3] === 0
        ? null
        : [...owner.slice(0, 3), (owner[3] as number) - 1]
      : owner;
  expect(transition(properties, before, after, moved, radii)).toEqual({
    d_vpt_vt: { value: 50, min: 0 },
    d_posa: [0, 5, 10, 15, 20],
    other: 3,
  });
  // Without a map the parameters are matched by their names. Parameters that are gone are removed.
  expect(transition(properties, before, after, null, radii)).toEqual({
    d_vpt_vt: 100,
    d_posa: [0, 5, 10, 15, 20],
    other: 3,
  });
  // For a parameter with a single value, the first value is used
  expect(
    transition(
      { d_posa: { '*value': [1, 2, 3], min: 0 } },
      before,
      [param('d_posa', ['components', 0])],
      null,
      radii,
    ),
  ).toEqual({
    d_posa: { value: 1, min: 0 },
  });
});

test('the parameters of a part with an error stay, as they were', () => {
  const options = { components: [{ name: 'd' }, { name: 'b' }], mass: [{ name: 'h' }] };
  const before = [
    param('d_xpos', ['components', 0]),
    param('d_vpt_vt', ['components', 0, 'vptraits']),
    param('b_xpos', ['components', 1]),
    param('h_m', ['mass', 0]),
  ];
  // The library can only describe the second component, which also has a new parameter
  const made = [param('b_xpos', ['components', 1]), param('b_s', ['components', 1])];
  expect(withPartsBefore(before, made, null, options).map((p) => p.name)).toEqual([
    'd_xpos',
    'd_vpt_vt',
    'b_xpos',
    'b_s',
    'h_m',
  ]);
  // The first component has been removed since, so the other one has moved to its place
  const moved = (owner: Path) =>
    owner[0] !== 'components'
      ? owner
      : owner[1] === 0
        ? null
        : ['components', 0, ...owner.slice(2)];
  expect(
    withPartsBefore(before, [], moved, { components: [{ name: 'b' }] }).map((p) => p.name),
  ).toEqual(['b_xpos']);
});

test('a component renamed keeps its values, each at its place, and the ties to them', () => {
  const disk: Path = ['components', 0];
  const before = [param('disk_posa', disk), param('disk_incl', disk)];
  const after = [param('gas_posa', disk), param('gas_incl', disk)];
  const radii = { before: () => [], after: () => [] };
  const properties = { disk_incl: 30, 'disk_posa[0]': 5, h_m: '2 * disk_incl + h_c' };
  expect(transition(properties, before, after, (owner) => owner, radii)).toEqual({
    gas_incl: 30,
    'gas_posa[0]': 5,
    h_m: '2 * gas_incl + h_c',
  });
});

test('the only trait of a component keeps its values as it becomes one of a list', () => {
  const before = [param('d_vpt_vt', ['components', 0, 'vptraits'])];
  const after = [param('d_vpt_vt', ['components', 0, 'vptraits', 0])];
  const radii = { before: () => [], after: () => [] };
  expect(transition({ d_vpt_vt: 100 }, before, after, (owner) => owner, radii)).toEqual({
    d_vpt_vt: 100,
  });
});
