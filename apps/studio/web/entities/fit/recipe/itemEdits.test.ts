import { expect, test } from 'vitest';
import {
  withItemName,
  withItemPlaced,
  withItems,
  withObservation,
  withObservationPiece,
  withoutItem,
} from './itemEdits';
import { itemsOf } from './items';

const galaxy = (piece: string, name: string | null = null) => ({ name, piece, options: null });

test('a galaxy added has the layer of its values, saved or not', () => {
  const none = new Set<string>();
  const fit = withItems({ galaxies: [], observations: [] }, 'galaxies', [galaxy('ngc')], none);
  expect(fit.params).toEqual(['ngc']);
  expect(withObservation(fit, 'hi', none).params).toEqual(['ngc']);
  expect(withItemName(fit, 'galaxies', 0, 'disk', [], none).params).toEqual([
    { of: 'disk', use: 'ngc' },
  ]);
  expect(withItems(fit, 'galaxies', [galaxy('ugc')], none).params).toEqual(['ugc']);
  expect(withoutItem(fit, 'galaxies', 0, [], none).params).toEqual([]);
});

test('another piece for an observation leaves its name, its data and the others', () => {
  const fit = {
    galaxies: ['ngc'],
    observations: ['co', { name: 'deep', use: 'hi' }, 'halpha'],
    datasets: [null, 'cube', null],
  };
  expect(withObservationPiece(fit, 1, 'wide', new Set())).toMatchObject({
    ...fit,
    observations: ['co', { name: 'deep', use: 'wide' }, 'halpha'],
  });
});

test('a fit that gives the values of a galaxy itself stays so until they are saved', () => {
  const own = { properties: { disk_incl: 30 } };
  const fit = { galaxies: ['ngc'], observations: ['hi'], params: [own] };
  expect(withItems(fit, 'observations', [], new Set()).params).toEqual([own]);
  expect(
    withItems(fit, 'galaxies', [...itemsOf(fit, 'galaxies'), galaxy('ugc', 'ugc')], new Set())
      .params,
  ).toEqual([{ of: 'ugc', use: 'ugc' }, own]);
  expect(withItems(fit, 'observations', [], new Set(['ngc'])).params).toEqual(['ngc', own]);
});

test('the only galaxy of a fit is named as a second comes, with its parameters', () => {
  const one = withItemPlaced({}, 'galaxies', 'ngc', [], new Set());
  expect(one.galaxies).toEqual(['ngc']);
  const own = { ...one, params: ['ngc', { properties: { disk_incl: 30 } }] };
  const two = withItemPlaced(own, 'galaxies', 'ngc', ['disk_incl'], new Set(['ngc']));
  expect(itemsOf(two, 'galaxies').map(({ name }) => name)).toEqual(['ngc', 'ngc2']);
  expect(two.params).toContainEqual({ properties: { ngc_disk_incl: 30 } });
});

test('a lens of a fit always has a name, that no other item has', () => {
  const fit = { galaxies: [{ name: 'arc', use: 'ngc' }], observations: [] };
  const placed = withItemPlaced(fit, 'lenses', 'arc', [], new Set());
  expect(itemsOf(placed, 'lenses')).toEqual([{ name: 'arc2', piece: 'arc', options: null }]);
});

test('a galaxy renamed keeps its values, and the ties to them', () => {
  const own = { big_vsys: 5, small_vsys: 'big_vsys', small_incl: 'big_incl + small_posa' };
  const fit = {
    galaxies: [
      { name: 'big', use: 'ngc' },
      { name: 'small', use: 'ugc' },
    ],
    observations: ['hi'],
    params: { properties: own },
  };
  const params = withItemName(
    fit,
    'galaxies',
    0,
    'main',
    ['big_vsys', 'big_incl'],
    new Set(),
  ).params;
  expect(params).toEqual({
    properties: { small_vsys: 'main_vsys', small_incl: 'main_incl + small_posa', main_vsys: 5 },
  });
});
