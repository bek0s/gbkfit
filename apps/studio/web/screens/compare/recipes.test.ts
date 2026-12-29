import { expect, test } from 'vitest';
import { differencesOf, type RecipeOf } from './recipes';

const recipe = (
  title: string,
  galaxy: string | null,
  fitter: object,
  params: object,
): RecipeOf => ({
  title,
  config: { fitter, params } as RecipeOf['config'],
  sources: {
    file: `setups/${title}.yaml`,
    galaxies: [galaxy === null ? `setups/${title}.yaml` : `galaxies/${galaxy}.yaml`],
    observations: ['observations/o.yaml'],
  },
});

test('only what differs is told, and recipes not read yet tell nothing', () => {
  const [a, b, c] = [
    recipe('a', 'disk', { type: 'x' }, { p: 1 }),
    recipe('b', 'disk', { type: 'y' }, { p: 2 }),
    recipe('c', 'disk', { type: 'x' }, { p: 1 }),
  ];
  expect(differencesOf([a, c], undefined)).toEqual([]);
  expect(differencesOf([a, { ...b, config: null }], undefined)).toEqual([]);
  expect(differencesOf([a, b, c], undefined)).toEqual([
    { title: 'Fitter', values: ['x', 'y', 'x'] },
    { title: 'Parameters', values: ['its own', 'its own', 'as a'] },
  ]);
  // (other models have other parameters)
  expect(differencesOf([a, recipe('d', null, { type: 'x' }, { p: 2 })], undefined)).toEqual([
    { title: 'Galaxies', values: ['disk', 'in the fit'] },
  ]);
});

test('an option of a fitter is told as set, or by its default, or by what none does', () => {
  const defs = {
    Fitter: {
      title: 'Fitter',
      properties: {
        type: { const: 'x' },
        most: { title: 'Most evaluations', default: null, unset: 'no limit' },
        method: {
          oneOf: [
            { const: 'trf', title: 'Reflective' },
            { const: 'lm', title: 'Levenberg' },
          ],
          default: 'trf',
          title: 'Method',
        },
      },
    },
    fitter: { oneOf: [{ $ref: '#/$defs/Fitter' }] },
  };
  const of = (title: string, options: object) =>
    recipe(title, 'disk', { type: 'x', ...options }, {});
  const rows = differencesOf([of('a', {}), of('b', { most: 8, method: 'lm' })], defs);
  expect(rows).toEqual([
    { title: 'Most evaluations', values: ['no limit', '8'] },
    { title: 'Method', values: ['Reflective', 'Levenberg'] },
  ]);
  // (a fitter without them says nothing of them)
  expect(differencesOf([of('a', {}), recipe('c', 'disk', { type: 'y' }, {})], defs)).toEqual([
    { title: 'Fitter', values: ['Fitter', 'y'] },
  ]);
});
