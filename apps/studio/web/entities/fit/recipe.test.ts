import { expect, test } from 'vitest';
import {
  currentProperties,
  itemsOf,
  leftoverKeys,
  placesOf,
  withFitterOf,
  withItemName,
  withItemPlaced,
  withItems,
  withMissingResidual,
  withObservation,
  withoutItem,
  withOwnProperty,
  withSolves,
  withValuesOf,
} from './recipe';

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

test('a fit without a likelihood of its own is given the residual of a missing value', () => {
  expect(withMissingResidual({ observations: ['maps'] })).toEqual({
    observations: ['maps'],
    likelihoods: { type: 'gauss', missing_residual: 3 },
  });
  const own = { observations: ['maps'], likelihoods: { type: 'gauss', missing_residual: 5 } };
  expect(withMissingResidual(own)).toEqual(own);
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
  // (the library could not tell the parameters)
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

test('a flux scale without a value is solved from the data, in the recipe', () => {
  const solve = { type: 'gauss', mean: 1, std: 0.5, min: 0 };
  const scale = (name: string, properties = {}) => ({ name, properties, solve });
  const incl = { name: 'incl', properties: {}, solve: null };
  const fit = { galaxies: ['ngc'], observations: ['hi'], params: ['ngc'] };
  const solved = withSolves(fit, [incl, scale('hi_flux_scale')]);
  expect(solved.params).toEqual(['ngc', { properties: { hi_flux_scale: { solve } } }]);
  // (as it is, once it has one: its own, or that of a layer)
  expect(withSolves(solved, [incl, scale('hi_flux_scale', { hi_flux_scale: { solve } })])).toBe(
    solved,
  );
  expect(withSolves(fit, [scale('hi_flux_scale', { hi_flux_scale: 1 })])).toBe(fit);
  // (one set since it was described stays)
  const set = withOwnProperty(fit, 'hi_flux_scale', 2);
  expect(withSolves(set, [scale('hi_flux_scale')])).toBe(set);
  // (the solve of an observation taken out goes; a value stays, left over)
  expect(withSolves(solved, [incl]).params).toEqual(['ngc', { properties: {} }]);
  expect(withSolves(set, [incl])).toBe(set);
  expect(withSolves(solved, [])).toBe(solved);
});

test('a new run takes the values, the limits and the ties of a run', () => {
  const fit = { params: ['ngc', { properties: { incl: 30, 'vt[0]': 5, vsys: { value: 1 } } }] };
  const run = {
    params: {
      properties: {
        incl: { value: 55, min: 20, max: 85 },
        'vt[0:2]': 80,
        posa: 'gone + 1',
        gone: 3,
      },
    },
  };
  const next = withValuesOf(fit, ['incl', 'vt', 'vsys', 'posa'], run);
  // (vsys is as it was: the run had none; posa is tied to what is gone)
  expect(next.params).toEqual([
    'ngc',
    { properties: { vsys: { value: 1 }, incl: { value: 55, min: 20, max: 85 }, 'vt[0:2]': 80 } },
  ]);
});

test('a new run takes the fitter and the bootstrap of a run', () => {
  const run = { fitter: { type: 'scipy', xtol: 1e-6 }, bootstrap: { nsamples: 50 } };
  expect(withFitterOf({ fitter: 'fast' }, run, { xtol: 1e-6, type: 'scipy' })).toEqual({
    fitter: 'fast',
    bootstrap: { nsamples: 50 },
  });
  expect(withFitterOf({ fitter: 'fast' }, run, { type: 'scipy' })).toEqual(run);
  expect(withFitterOf({ ...run, workers: 2 }, { fitter: { type: 'emcee' } }, null)).toEqual({
    fitter: { type: 'emcee' },
    workers: 2,
  });
});

test('the parts of a fit are called by their names in it, else by those of their pieces', () => {
  const setup = {
    galaxies: 'disk',
    observations: [{ name: 'cube', use: 'hi' }, 'image', { type: 'pixel_spectra' }],
    datasets: ['data', null, { type: 'pixel_spectra' }],
  };
  expect(placesOf(setup)).toEqual([
    { path: ['galaxies', 0], label: 'The galaxy disk' },
    { path: ['observations', 0], label: 'The observation cube' },
    { path: ['observations', 1], label: 'The observation image' },
    { path: ['observations', 2], label: 'The observation written in the fit' },
    { path: ['datasets', 0], label: 'The dataset data' },
    { path: ['datasets', 2], label: 'The dataset written in the fit' },
  ]);
});
