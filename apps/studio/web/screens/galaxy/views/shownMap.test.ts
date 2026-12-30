import { describe, expect, it } from 'vitest';
import type { GalaxyPicture } from '@/entities/galaxy/queries';
import type { GalaxyQuantity } from '@/shared/api/contract';
import { shownMapOf } from './shownMap';

// A galaxy of 2 by 2 pixels with the given maps; `component` is null for a map of all the
// components
const galaxyOf = (
  maps: [component: string | null, quantity: GalaxyQuantity, values: number[]][],
  systemic: number | null = null,
): GalaxyPicture => ({
  size: 2,
  pixel_scale: 1,
  centre: [0, 0],
  systemic_velocity: systemic,
  extras: [],
  maps: maps.map(([component, quantity, values]) => ({
    component,
    quantity,
    array: '',
    unit: '',
    values: Float32Array.from(values),
  })),
});

// A disk of gas, and stars without motions that are brighter than the gas in the last pixel
const GAS_AND_STARS = galaxyOf(
  [
    ['gas', 'surface_brightness', [100, 50, 1, 0.25]],
    ['gas', 'velocity', [90, 130, 100, 700]],
    ['stars', 'surface_brightness', [0, 0, 0, 1000]],
    [null, 'surface_brightness', [100, 50, 1, 1000.25]],
    [null, 'velocity', [90, 130, 100, 700]],
  ],
  100,
);

describe('a map of a galaxy', () => {
  it('has velocities where what has them has light, about the systemic velocity', () => {
    const map = shownMapOf(GAS_AND_STARS, 'velocity', null, 'linear');
    expect([...map.values]).toEqual([90, 130, 100, NaN]);
    expect(map.range).toEqual([70, 130]);
    expect(map.bar).toEqual([70, 130]);
  });

  it('spans its velocities where there is no systemic one', () => {
    const { range } = shownMapOf(
      { ...GAS_AND_STARS, systemic_velocity: null },
      'velocity',
      'gas',
      'linear',
    );
    expect(range).toEqual([90, 130]);
  });

  it('draws the light on its scale, and says it as it is', () => {
    const map = shownMapOf(GAS_AND_STARS, 'light', 'gas', 'log');
    expect(map.shown[0]).toBeCloseTo(2);
    expect(map.range).toEqual([expect.closeTo(-2), expect.closeTo(2)]);
    expect([...map.values]).toEqual([100, 50, 1, 0.25]);
    expect(map.bar).toEqual([expect.closeTo(0.01), 100]);
  });

  it('has the speed of the motions along both axes', () => {
    const galaxy = galaxyOf([
      ['gas', 'surface_brightness', [1, 1, 1, 0]],
      ['gas', 'velocity_x', [3, 0, -6, 9]],
      ['gas', 'velocity_y', [4, 0, 8, 9]],
    ]);
    expect([...shownMapOf(galaxy, 'speed', 'gas', 'linear').values]).toEqual([5, 0, 10, NaN]);
  });

  it('is empty of what the galaxy has not', () => {
    const map = shownMapOf(GAS_AND_STARS, 'velocity', 'stars', 'linear');
    expect(map.any).toBe(false);
    expect([...map.values]).toEqual([NaN, NaN, NaN, NaN]);
  });
});
