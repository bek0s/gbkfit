import { expect, test } from 'vitest';
import { withFitterOf, withValuesOf } from './ofRun';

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
  // The run had no vsys, so the value of the setup stays. posa is left out, because it is tied to a
  // parameter that the setup does not have.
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
