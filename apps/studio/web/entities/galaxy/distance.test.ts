import { expect, test } from 'vitest';
import { param } from '@/entities/parameter/testParam';
import { distanceOf } from './distance';

const DISTANCE = param('distance', ['distance'], 1, { unit: 'Mpc', default: 10 });

test('a distance is known where its parameter has a value', () => {
  const at = (property: unknown) => distanceOf([DISTANCE], { distance: property })?.mpc;
  expect(at(20)).toBe(20);
  expect(at({ value: 20 })).toBe(20);
  expect(at(undefined)).toBe(10);
  expect(at('2 * other')).toBeNull();
});

test('a distance without a parameter is none that can be set', () => {
  expect(distanceOf([param('disk_vsys', ['components', 0])], {})).toBeNull();
});
