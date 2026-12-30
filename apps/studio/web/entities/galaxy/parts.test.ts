import { expect, test } from 'vitest';
import type { Defs } from '@/entities/library/schema';
import {
  nameBase,
  partsOfMass,
  partsOfType,
  roleText,
  settingsOfType,
  startOfPart,
  withDirection,
  withReferencesRenamed,
  type ComponentTypes,
} from './parts';

const ref = (name: string) => ({ $ref: `#/$defs/${name}` });
const family = (...members: [type: string, options?: object][]) => ({
  oneOf: members.map(([type, options]) => ({ properties: { type: { const: type }, ...options } })),
});

const DEFS = {
  component: {
    oneOf: [
      {
        properties: {
          type: { const: 'line_thin_disk' },
          name: { type: 'string' },
          rings: {
            title: 'Rings',
            anyOf: [ref('Nodes'), { type: 'array', items: { type: 'number' } }],
          },
          vptraits: {
            title: 'Velocity',
            anyOf: [ref('vpt'), { type: 'array', items: ref('vpt') }],
          },
          vhtraits: {
            anyOf: [
              ref('vht'),
              { type: 'array', items: { anyOf: [ref('vht'), { type: 'null' }] } },
              { type: 'null' },
            ],
          },
          opacity: { type: 'number' },
        },
        required: ['type', 'rings', 'vptraits'],
      },
    ],
  },
  mass_component: family(
    ['halo', { profile: ref('halo_profile'), radius: { type: 'number' } }],
    ['traced_thin_disk', { component: { type: 'string', references: 'components' } }],
  ),
  gravity: family(
    ['newton'],
    ['yukawa', { screened: { type: 'array', references: 'mass' }, inner: ref('gravity') }],
  ),
  halo_profile: family(['nfw']),
  vpt: family(['arctan'], ['uniform']),
  vht: family(['exponential']),
  Nodes: { properties: { step: { type: 'number' } }, examples: [{ step: 5 }] },
} as unknown as Defs;

const TYPES = {
  line_thin_disk: {
    role: 'line',
    role_title: 'Lines',
    parts: [
      { option: 'rings', heights: null },
      { option: 'vptraits', heights: 'vhtraits' },
      { option: 'gone', heights: null },
    ],
    traits: { vpt: ['arctan'] },
    directions: ['tangential', 'radial'],
    dispersion_directions: [],
  },
} as unknown as ComponentTypes;

const [RINGS, VELOCITY] = partsOfType(DEFS, TYPES, 'line_thin_disk');

test('rings have options of their own, and radii are not a list of items', () => {
  expect(RINGS).toMatchObject({ family: null, def: 'Nodes', many: false, optional: false });
  expect(startOfPart(DEFS, RINGS)).toEqual({ step: 5 });
  expect(startOfPart(DEFS, VELOCITY)).toEqual({});
});

test('traits are a list of members of a family, each with its height', () => {
  expect(VELOCITY).toMatchObject({
    title: 'Velocity',
    family: 'vpt',
    def: null,
    many: true,
    optional: false,
    nullable: false,
    types: ['arctan'],
    directions: ['tangential', 'radial'],
  });
  expect(VELOCITY.heights).toMatchObject({
    family: 'vht',
    many: true,
    optional: true,
    nullable: true,
    types: null,
    directions: null,
  });
});

test('a part that the schema does not have is left out', () => {
  expect(partsOfType(DEFS, TYPES, 'line_thin_disk')).toHaveLength(2);
  expect(partsOfType(DEFS, TYPES, 'unknown')).toEqual([]);
  expect(partsOfType(undefined, TYPES, 'line_thin_disk')).toEqual([]);
});

test('what is neither a part, nor a height, nor in the head is a setting', () => {
  expect(settingsOfType(DEFS, TYPES, 'line_thin_disk')).toEqual(['opacity']);
});

test('the parts of a mass are its options of a family', () => {
  expect(partsOfMass(DEFS, 'halo').map(({ option }) => option)).toEqual(['profile']);
});

test('a direction that a part does not take becomes its first', () => {
  const trait = { type: 'arctan', direction: 'vertical' };
  expect(withDirection(trait, VELOCITY)).toEqual({ type: 'arctan', direction: 'tangential' });
  const radial = { type: 'arctan', direction: 'radial' };
  expect(withDirection(radial, VELOCITY)).toBe(radial);
  expect(withDirection(trait, RINGS)).toBe(trait);
});

test('a component that is renamed keeps the masses that follow it', () => {
  const galaxy = {
    components: [{ type: 'line_thin_disk', name: 'gas' }],
    mass: [
      { type: 'traced_thin_disk', name: 'gas', component: 'gas' },
      { type: 'traced_thin_disk', component: 'stars' },
    ],
  };
  expect(withReferencesRenamed(DEFS, galaxy, 'components', 'gas', 'h1')).toEqual({
    components: [{ type: 'line_thin_disk', name: 'gas' }],
    mass: [
      { type: 'traced_thin_disk', name: 'gas', component: 'h1' },
      { type: 'traced_thin_disk', component: 'stars' },
    ],
  });
});

test('a mass that is renamed is renamed in lists, and at any depth', () => {
  const gravity = (names: string[]) => ({
    gravity: {
      type: 'yukawa',
      screened: names,
      inner: { type: 'yukawa', screened: names },
    },
  });
  expect(withReferencesRenamed(DEFS, gravity(['gas', 'halo']), 'mass', 'gas', 'h1')).toEqual(
    gravity(['h1', 'halo']),
  );
  expect(withReferencesRenamed(DEFS, gravity(['gas']), 'components', 'gas', 'h1')).toEqual(
    gravity(['gas']),
  );
});

test('a component is named by the last word of its type, and said by its role', () => {
  expect(nameBase('line_thin_disk')).toBe('disk');
  expect(roleText(TYPES, { type: 'line_thin_disk', lines: 'halpha' })).toBe('lines halpha');
  expect(roleText(undefined, { type: 'line_thin_disk' })).toBe('line_thin_disk');
});
