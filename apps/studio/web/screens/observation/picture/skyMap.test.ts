import { describe, expect, it } from 'vitest';
import { rangeOfBoth, whereBright } from './skyMap';

describe('the values of a map where its light is bright', () => {
  const values = Float32Array.of(10, 20, 30, 40);

  it('are not there where it is faint, or has no value', () => {
    const light = Float32Array.of(1, 0.001, NaN, 0.5);
    expect([...whereBright(values, light, 0.01)]).toEqual([10, NaN, NaN, 40]);
  });

  it('are all there while the light is not known', () => {
    expect(whereBright(values, undefined, 0.01)).toBe(values);
  });
});

describe('the range of two maps', () => {
  it('spans both, and is that of neither without one', () => {
    expect(rangeOfBoth([-1, 5], [0, 7])).toEqual([-1, 7]);
    expect(rangeOfBoth(null, [0, 7])).toBeNull();
  });
});
