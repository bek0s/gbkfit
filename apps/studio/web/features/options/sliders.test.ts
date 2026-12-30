import { expect, test } from 'vitest';
import { sliderOf, SPEEDS } from './sliders';

test('a number with two ends of its own slides between them, not onto one it cannot be', () => {
  expect(sliderOf('q', {}, { exclusiveMinimum: 0, maximum: 1 })).toEqual({
    min: 0.01,
    max: 1,
    step: 0.01,
  });
});

test('one without is by its unit or its name', () => {
  expect(sliderOf('position_angle', { unit: 'deg' }, {})).toMatchObject({ min: 0, max: 180 });
  expect(sliderOf('sigma', { unit: 'km/s' }, { exclusiveMinimum: 0 })).toBe(SPEEDS);
  expect(sliderOf('fwhm', { unit: 'arcsec' }, { minimum: 0 })).toMatchObject({ isLog: true });
  expect(sliderOf('beta', {}, { exclusiveMinimum: 1 })?.min).toBeGreaterThan(1);
  expect(sliderOf('beta', {}, { exclusiveMinimum: 0 })?.min).toBeLessThan(1);
});

test('one that can be of any size has no slider', () => {
  expect(sliderOf('sigma', { unit: 'km/s' }, {})).toBeNull();
  expect(sliderOf('count', {}, { minimum: 0 })).toBeNull();
});
