import { expect, test } from 'vitest';
import type { Param } from '@/entities/parameter/params';
import { kpcPerArcsecOf } from './distance';

const DISTANCE = { name: 'distance', owner: ['distance'], unit: 'Mpc', default: 10 } as Param;

test('an arcsec is as long as the parameter of the distance says', () => {
  const at = (property: unknown) =>
    kpcPerArcsecOf({ params: [DISTANCE], properties: { distance: property }, kpcPerArcsec: 9 });
  expect(at(20)).toBeCloseTo(0.09696, 5);
  expect(at({ value: 20 })).toBeCloseTo(0.09696, 5);
  expect(at(undefined)).toBeCloseTo(0.04848, 5);
  expect(at('2 * other')).toBeNull();
});

test('of a distance without a parameter it is what the library says', () => {
  expect(kpcPerArcsecOf({ params: [], properties: {}, kpcPerArcsec: 0.4 })).toBe(0.4);
});
