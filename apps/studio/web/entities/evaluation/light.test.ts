import { describe, expect, it } from 'vitest';
import { whereBright } from './light';

describe('the values of a map where its light is bright', () => {
  const values = Float32Array.of(10, 20, 30, 40);
  const light = Float32Array.of(1, 0.001, NaN, 0.5);

  it('are not there where it is faint, or has no value', () => {
    expect([...whereBright(values, light, 0.01)]).toEqual([10, NaN, NaN, 40]);
  });

  it('are not there where it is a small share of another', () => {
    const whole = Float32Array.of(1, 0.002, 1, 100);
    expect([...whereBright(values, light, 0.01, whole)]).toEqual([10, 20, NaN, NaN]);
  });

  it('are all there while the light is not known', () => {
    expect(whereBright(values, undefined, 0.01)).toBe(values);
  });
});
