import { expect, test } from 'vitest';
import { withItems } from './itemEdits';
import { currentProperties, giversOf, leftoverKeys, withOwnProperty } from './layers';

test('the properties of a fit are its own as they are, over those described', () => {
  const setup = { params: ['ngc', { properties: { disk_incl: { value: 40 } } }] };
  const params = [{ properties: { disk_incl: 30 } }, { properties: { disk_posa: 10 } }];
  expect(currentProperties(setup, params)).toEqual({ disk_incl: { value: 40 }, disk_posa: 10 });
});

test('the values of what a galaxy no longer has are left over', () => {
  const setup = {
    params: [
      'ngc',
      {
        properties: { disk_incl: 40, 'disk_vt[0]': 3, 'halo_vt[1]': 5, halo_log_m: { value: 11 } },
      },
    ],
  };
  expect(leftoverKeys(setup, [{ name: 'disk_incl' }, { name: 'disk_vt' }])).toEqual([
    'halo_vt[1]',
    'halo_log_m',
  ]);
  // Without parameters the library was not able to describe the setup
  expect(leftoverKeys(setup, [])).toEqual([]);
});

test('the one layer of a fit written by hand stays one, not a list', () => {
  const fit = {
    galaxies: ['ngc'],
    observations: ['hi'],
    params: { properties: { disk_incl: 30 } },
  };
  expect(withOwnProperty(fit, 'disk_incl', 40).params).toEqual({ properties: { disk_incl: 40 } });
  expect(withItems(fit, 'observations', [], new Set(['ngc'])).params).toEqual(['ngc', fit.params]);
});

test('the values of a galaxy are of its piece, of the fit, of both or of neither', () => {
  const own = { properties: { 'disk_vt[0]': 3 } };
  const valued = new Set(['ngc']);
  const of = (params: unknown[], piece: string | null = 'ngc') =>
    giversOf({ galaxies: ['ngc'], params }, piece, ['disk_incl', 'disk_vt'], valued);
  expect(of(['ngc', own])).toEqual({ ofPiece: true, ofFit: true });
  expect(of(['ngc'])).toEqual({ ofPiece: true, ofFit: false });
  // The section params does not name the piece, or the galaxy is written in the fit
  expect(of([own])).toEqual({ ofPiece: false, ofFit: true });
  expect(of([], null)).toEqual({ ofPiece: false, ofFit: false });
});
