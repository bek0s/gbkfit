import { expect, test } from 'vitest';
import type { RecipeChange } from '@/shared/api/contract';
import { changeTexts } from './changes';

const member = (type: string, title: string, options: object = {}) => ({
  title,
  properties: { type: { const: type }, name: { title: 'Name' }, ...options },
});
const some = (family: string) => ({
  anyOf: [
    { $ref: `#/$defs/${family}` },
    { type: 'array', items: { $ref: `#/$defs/${family}` } },
    { type: 'null' },
  ],
});

const schema = {
  properties: {
    galaxies: { type: 'array', items: { $ref: '#/$defs/Galaxy' } },
    observations: some('observation'),
    fitter: { $ref: '#/$defs/fitter' },
  },
  $defs: {
    Galaxy: {
      properties: { components: some('component'), mass: { title: 'Mass', ...some('mass') } },
    },
    component: {
      oneOf: [
        member('disk', 'Thin disk', {
          vptraits: { title: 'Velocity', ...some('vpt') },
          loose: { type: 'boolean', title: 'Centre per ring', default: false },
        }),
        member('cone', 'Cone'),
      ],
    },
    mass: {
      oneOf: [member('halo', 'Halo', { profile: { title: 'Profile', $ref: '#/$defs/profile' } })],
    },
    profile: { oneOf: [member('nfw', 'NFW'), member('burkert', 'Burkert')] },
    vpt: { oneOf: [member('arctan', 'Arctan'), member('tanh', 'Tanh')] },
    observation: {
      oneOf: [
        member('cube', 'Cube', {
          size: { title: 'Pixels' },
          step: { title: 'Pixel size' },
          rota: { title: 'Rotation' },
          mask: { title: 'Mask', format: 'path' },
        }),
      ],
    },
    fitter: {
      oneOf: [
        member('lsq', 'Least squares'),
        member('emcee', 'Emcee', { nsteps: { title: 'Steps', default: 100 } }),
      ],
    },
  },
};

// `before` or `after` is null if the option is absent
const change = (
  path: RecipeChange['path'],
  owner: string | null,
  before: unknown,
  after: unknown,
): RecipeChange => ({
  path,
  owners: path.map((_, i) => (i === path.length - 1 ? owner : null)),
  before: before === null ? null : { value: before },
  after: after === null ? null : { value: after },
});

test('pieces are told by their names and the titles of their types', () => {
  const at = ['galaxies', 0, 'components'];
  expect(
    changeTexts(
      [
        change(['galaxies', 0, 'mass', 'halo', 'profile', 'type'], 'burkert', 'nfw', 'burkert'),
        change([...at, 'wind'], null, null, { type: 'cone', name: 'wind' }),
        change([...at, 'bar'], null, { type: 'disk', name: 'bar' }, null),
        change([...at, 'disk', 'vptraits', 1], null, null, { type: 'tanh' }),
        change([...at, 'disk', 'loose'], 'disk', null, true),
        change(['fitter', 'type'], 'emcee', 'lsq', 'emcee'),
        // A parameter of the halo, which changes with its profile
        change(['params', 'properties', 'halo_c'], null, 12, null),
      ],
      schema,
    ).all,
  ).toEqual([
    'halo profile: NFW → Burkert',
    '+ wind (Cone)',
    '− bar (Thin disk)',
    '+ disk velocity (Tanh)',
    'fitter: Least squares → Emcee',
    'disk centre per ring: no → yes',
  ]);
});

test('parameters are told by how they are set, or by their numbers', () => {
  const of = (name: string, ...rest: unknown[]) =>
    change(
      ['params', 'properties', name, ...(rest.slice(0, -2) as string[])],
      null,
      rest.at(-2),
      rest.at(-1),
    );
  expect(
    changeTexts(
      [
        of('posa', 60, { value: 60, min: 0, max: 180 }),
        of('incl', 50, 55.5),
        of('vsys', 'min', 380, 300),
        of('vt', [1, 2, 3, 4], [1, 2, 3, 5]),
        of('xpos', 0, 'disk_xpos'),
        of('size', null, 3),
      ],
      schema,
    ).all,
  ).toEqual([
    'posa: fixed → free',
    'incl: 50 → 55.5',
    'vsys min: 380 → 300',
    'vt: changed',
    'xpos: fixed → tied',
    'size: not set → fixed',
  ]);
});

test('several options of one piece are one short text', () => {
  const of = (key: string, before: unknown, after: unknown) =>
    change(['observations', 0, key], 'cube', before, after);
  const { short, all } = changeTexts(
    [
      of('size', null, [10, 12]),
      of('mask', 'data/a.fits', 'data/b.fits'),
      of('rota', 0, 20),
      change(['fitter', 'nsteps'], 'emcee', null, 200),
    ],
    schema,
  );
  expect(short).toEqual(['observation: 3 changes', 'fitter steps: 100 → 200']);
  expect(all).toEqual([
    'observation pixels: none → 10, 12',
    'observation mask: a.fits → b.fits',
    'observation rotation: 0 → 20',
    'fitter steps: 100 → 200',
  ]);
});
