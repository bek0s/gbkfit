import { expect, test } from 'vitest';
import type { ComponentTypes } from '@/entities/galaxy/parts';
import type { Defs } from '@/entities/library/schema';
import type { Param } from '@/entities/parameter/param';
import { sectionsOf } from './sections';

const PATH = ['components', 0];
const family = (type: string) => ({ oneOf: [{ properties: { type: { const: type } } }] });
const optionsOf = (type: string, keys: string[], more: object = {}) => ({
  properties: {
    type: { const: type },
    name: {},
    ...Object.fromEntries(keys.map((key) => [key, {}])),
    ...more,
  },
});
const traits = (name: string) => ({ type: 'array', items: { $ref: `#/$defs/${name}` } });

const defs = {
  Nodes: {},
  vpt: family('arctan'),
  light_profile: family('sersic'),
  component: {
    oneOf: [
      optionsOf('disk', ['loose', 'interp', 'unit', 'dtype', 'fluid'], {
        rnodes: { $ref: '#/$defs/Nodes', title: 'Rings' },
        vptraits: traits('vpt'),
        lines: {},
        clouds: {},
      }),
      optionsOf('spheroid', ['rnodes', 'rmax', 'norbits', 'interp'], {
        profile: { $ref: '#/$defs/light_profile' },
        kinematics: {},
      }),
    ],
  },
} as unknown as Defs;
const typeOf = (shape: string, parts: string[]) => ({
  shape,
  parts: parts.map((option) => ({ option, heights: null })),
  traits: {},
});
const types = {
  disk: typeOf('thin_disk', ['rnodes', 'vptraits', 'lines', 'clouds']),
  spheroid: typeOf('orbit_spheroid', ['profile', 'kinematics']),
} as unknown as ComponentTypes;

const paramsOf = (component: string, ...keys: string[]) =>
  keys.map((key) => ({ name: `${component}_${key}`, key, owner: PATH }) as Param);
const optionsIn = (parts: { option: string }[]) => parts.map(({ option }) => option);

test('the rings of a disk go with their options, its frame with those of its centre', () => {
  const params = paramsOf('disk', 'xpos', 'incl', 'flux');
  const { geometry, traits, light, physics } = sectionsOf({ type: 'disk' }, PATH, {
    defs,
    types,
    params,
  });
  expect(geometry.rings).toEqual({ option: 'rnodes', title: 'Rings', isPart: true });
  expect(geometry.ringOptions).toEqual(['interp']);
  expect(geometry.frame).toEqual(params.slice(0, 2));
  expect(geometry.frameOptions).toEqual(['loose']);
  expect(geometry.others).toEqual(['dtype']);
  expect(optionsIn(traits)).toEqual(['vptraits']);
  expect(light.params).toEqual(params.slice(2));
  expect(light.options).toEqual(['unit']);
  expect(optionsIn(light.parts)).toEqual(['lines']);
  expect(optionsIn(physics.parts)).toEqual(['clouds']);
  expect(physics.hasFluid).toBe(true);
});

test('without a frame, the options of its centre go with the rings', () => {
  const { geometry } = sectionsOf({ type: 'disk' }, PATH, { defs, types, params: [] });
  expect(geometry.ringOptions).toEqual(['interp', 'loose']);
});

test('the nodes of a spheroid are a setting, and its other parameters of its motion', () => {
  const params = paramsOf('bulge', 'xpos', 'beta');
  const { geometry, light, physics } = sectionsOf({ type: 'spheroid' }, PATH, {
    defs,
    types,
    params,
  });
  expect(geometry.rings).toMatchObject({ option: 'rnodes', isPart: false });
  expect(geometry.extent).toEqual(['rmax']);
  expect(optionsIn(geometry.parts)).toEqual(['profile']);
  expect(light.params).toEqual([]);
  expect(physics.motion.params).toEqual(params.slice(1));
  expect(physics.motion.options).toEqual(['norbits']);
  expect(optionsIn(physics.motion.parts)).toEqual(['kinematics']);
});
