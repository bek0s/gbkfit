import { expect, test } from 'vitest';
import type { Defs } from '@/entities/library/schema';
import type { Param } from '@/entities/parameter/params';
import {
  withComponent,
  withComponentCopied,
  withMass,
  withoutPiece,
  withPieceNamed,
} from './pieces';

// (a disk of mass that follows a component by its name)
const DEFS = {
  component: { oneOf: [] },
  mass_component: {
    oneOf: [
      {
        properties: {
          type: { const: 'traced_thin_disk' },
          component: { type: 'string', references: 'components' },
        },
      },
    ],
  },
} as unknown as Defs;

const DISK = { type: 'line_thin_disk' };

test('a second component names the first, by which its parameters are known', () => {
  const { change, name, named } = withComponent({ components: DISK }, DEFS, 'dust_thin_disk');
  expect(change.options!.components).toEqual([
    { ...DISK, name: 'disk' },
    { type: 'dust_thin_disk', name: 'disk2' },
  ]);
  expect(name).toBe('disk2');
  expect(named).toEqual([{ from: 'component 1', to: 'disk' }]);
  expect(change.moved!(['components', 0])).toEqual(['components', 0]);
});

test('a copy stands after its component, with its values', () => {
  const galaxy = {
    options: {
      components: [
        { ...DISK, name: 'a' },
        { ...DISK, name: 'b' },
      ],
    },
    properties: { a_posa: 10, a_incl: { value: 60 }, b_posa: 3 },
  };
  const params = [
    { name: 'a_posa', owner: ['components', 0] },
    { name: 'a_incl', owner: ['components', 0] },
    { name: 'b_posa', owner: ['components', 1] },
  ] as Param[];
  const { change, name } = withComponentCopied(galaxy, 0, params);
  expect(name).toBe('a_copy');
  expect(change.options!.components).toMatchObject([
    { name: 'a' },
    { name: 'a_copy' },
    { name: 'b' },
  ]);
  expect(change.properties).toEqual({
    ...galaxy.properties,
    a_copy_posa: 10,
    a_copy_incl: { value: 60 },
  });
  expect(change.moved!(['components', 0, 'lines', 0])).toEqual(['components', 0, 'lines', 0]);
  expect(change.moved!(['components', 1])).toEqual(['components', 2]);
});

test('a copy of a component without a name names it too', () => {
  const galaxy = { options: { components: DISK }, properties: { posa: 10 } };
  const params = [{ name: 'posa', owner: ['components', 0] }] as Param[];
  const { change, name, own } = withComponentCopied(galaxy, 0, params);
  expect([own, name]).toEqual(['disk', 'disk_copy']);
  expect(change.properties).toEqual({ posa: 10, disk_copy_posa: 10 });
});

test('mass follows a component of its kind, and gives the galaxy a distance', () => {
  const options = {
    components: [
      { type: 'line_spheroid', name: 'bulge' },
      { ...DISK, name: 'disk' },
    ],
  };
  const { change, name } = withMass(options, DEFS, 'traced_thin_disk');
  expect(name).toBe('disk');
  expect(change.options).toEqual({
    ...options,
    distance: { type: 'parameter' },
    mass: [{ type: 'traced_thin_disk', component: 'disk', name: 'disk' }],
  });
});

test('what refers to a component follows its name', () => {
  const mass = [{ type: 'traced_thin_disk', component: 'a', name: 'm' }];
  const { options } = withPieceNamed(
    { components: [{ ...DISK, name: 'a' }], mass },
    DEFS,
    'components',
    0,
    'gas',
  );
  expect(options).toEqual({
    components: [{ ...DISK, name: 'gas' }],
    mass: [{ ...mass[0], component: 'gas' }],
  });
});

test('a component removed takes what it owns with it', () => {
  const { options, moved } = withoutPiece(
    { components: [{ name: 'a' }, { name: 'b' }] },
    'components',
    0,
  );
  expect(options).toEqual({ components: [{ name: 'b' }] });
  expect(moved!(['components', 0, 'vptraits', 1])).toBe(null);
  expect(moved!(['components', 1, 'vptraits', 1])).toEqual(['components', 0, 'vptraits', 1]);
  expect(moved!(['mass', 1])).toEqual(['mass', 1]);
});
