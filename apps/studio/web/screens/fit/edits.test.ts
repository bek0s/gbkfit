import { expect, test } from 'vitest';
import { withBestOf } from './edits';
import type { SetupParam } from './Recipe';

const param = (name: string, property: unknown, size = 1) => ({ name, size, default: null, properties: { [name]: property }, owner: [], solve: null }) as unknown as SetupParam;

test('the best values of a run are taken alone, the limits and what is free as they are', () => {
  const own = { incl: { value: 40, min: 20, max: 60 }, vsys: 455, posa: 'incl + 1' };
  const params = [param('incl', own.incl), param('vsys', own.vsys), param('posa', own.posa), param('vt', { value: 80, min: 0, max: 200 }, 3)];
  const fit = { galaxies: ['ngc'], params: ['ngc', { properties: own }] };
  const best = { incl: 47, vsys: 460, posa: 12, 'vt[1]': 90 };
  expect(withBestOf(fit, params, best).params).toEqual(['ngc', { properties: { incl: { value: 47, min: 20, max: 60 }, vsys: 460, posa: 'incl + 1', vt: { '*value': [80, 90, 80], min: 0, max: 200 } } }]);
});
