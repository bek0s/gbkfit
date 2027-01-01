import { expect, test } from 'vitest';
import { withOwnProperty } from './layers';
import { withSolves } from './solves';

test('a flux scale without a value is solved from the data, in the recipe', () => {
  const solve = { type: 'gauss', mean: 1, std: 0.5, min: 0 };
  const scale = (name: string, properties = {}) => ({
    name,
    properties,
    solve,
    is_solved_by_default: true,
  });
  // A brightness is solved only if the user says so
  const light = { ...scale('ngc_bulge_ie'), is_solved_by_default: false };
  const incl = { ...light, name: 'incl', solve: null };
  const fit = { galaxies: ['ngc'], observations: ['hi'], params: ['ngc'] };
  const solved = withSolves(fit, [incl, light, scale('hi_flux_scale')]);
  expect(solved.params).toEqual(['ngc', { properties: { hi_flux_scale: { solve } } }]);
  // Nothing changes if the scale has a property, in the fit's own layer or in another one
  expect(withSolves(solved, [incl, scale('hi_flux_scale', { hi_flux_scale: { solve } })])).toBe(
    solved,
  );
  expect(withSolves(fit, [scale('hi_flux_scale', { hi_flux_scale: 1 })])).toBe(fit);
  // A value that was set after the description was made stays
  const set = withOwnProperty(fit, 'hi_flux_scale', 2);
  expect(withSolves(set, [scale('hi_flux_scale')])).toBe(set);
  // The solve of a removed observation is removed, but a value stays
  expect(withSolves(solved, [incl]).params).toEqual(['ngc', { properties: {} }]);
  expect(withSolves(set, [incl])).toBe(set);
  expect(withSolves(solved, [])).toBe(solved);
});
