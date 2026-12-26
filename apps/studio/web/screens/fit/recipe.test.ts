import { expect, test } from 'vitest';
import { currentProperties, itemsOf, leftoverKeys, withItemName, withItems, withObservation, withoutItem, withOwnProperty } from './recipe';

const galaxy = (piece: string, name: string | null = null) => ({ name, piece, options: null });

test('a galaxy added has the layer of its values, saved or not', () => {
  const none = new Set<string>();
  const fit = withItems({ galaxies: [], observations: [] }, 'galaxies', [galaxy('ngc')], none);
  expect(fit.params).toEqual(['ngc']);
  expect(withObservation(fit, 'hi', none).params).toEqual(['ngc']);
  expect(withItemName(fit, 'galaxies', 0, 'disk', [], none).params).toEqual([{ of: 'disk', use: 'ngc' }]);
  expect(withItems(fit, 'galaxies', [galaxy('ugc')], none).params).toEqual(['ugc']);
  expect(withoutItem(fit, 'galaxies', 0, [], none).params).toEqual([]);
});

test('a fit that gives the values of a galaxy itself stays so until they are saved', () => {
  const own = { properties: { disk_incl: 30 } };
  const fit = { galaxies: ['ngc'], observations: ['hi'], params: [own] };
  expect(withItems(fit, 'observations', [], new Set()).params).toEqual([own]);
  expect(withItems(fit, 'galaxies', [...itemsOf(fit, 'galaxies'), galaxy('ugc', 'ugc')], new Set()).params).toEqual([{ of: 'ugc', use: 'ugc' }, own]);
  expect(withItems(fit, 'observations', [], new Set(['ngc'])).params).toEqual(['ngc', own]);
});

test('the properties of a fit are its own as they are, over those described', () => {
  const setup = { params: ['ngc', { properties: { disk_incl: { value: 40 } } }] };
  const params = [{ properties: { disk_incl: 30 } }, { properties: { disk_posa: 10 } }];
  expect(currentProperties(setup, params)).toEqual({ disk_incl: { value: 40 }, disk_posa: 10 });
});

test('the values of what a galaxy no longer has are left over', () => {
  const setup = { params: ['ngc', { properties: { disk_incl: 40, 'disk_vt[0]': 3, 'halo_vt[1]': 5, halo_log_m: { value: 11 } } }] };
  expect(leftoverKeys(setup, [{ name: 'disk_incl' }, { name: 'disk_vt' }])).toEqual(['halo_vt[1]', 'halo_log_m']);
});

test('the one layer of a fit written by hand stays one, not a list', () => {
  const fit = { galaxies: ['ngc'], observations: ['hi'], params: { properties: { disk_incl: 30 } } };
  expect(withOwnProperty(fit, 'disk_incl', 40).params).toEqual({ properties: { disk_incl: 40 } });
  expect(withItems(fit, 'observations', [], new Set(['ngc'])).params).toEqual(['ngc', fit.params]);
});
