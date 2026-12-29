import { describe, expect, it } from 'vitest';
import { fractionText, scaled } from './scale';

describe('the values of a response on a scale', () => {
  it('are fractions of its peak', () => {
    expect(scaled([0, 1, 2, 4], 4, 'linear')).toEqual([0, 0.25, 0.5, 1]);
    expect(fractionText(1, 4, 'linear')).toBe('0.2500 of the peak');
  });

  it('are the logarithms of them, down to a floor', () => {
    expect(scaled([0, 1e-9, 0.1, 1], 1, 'log')).toEqual([-5, -5, -1, 0]);
    expect(fractionText(0.01, 1, 'log')).toBe('10^-2.00 of the peak');
    expect(fractionText(0, 1, 'log')).toBe('below 10^-5 of the peak');
  });

  it('are as they are while it has no peak', () => {
    expect(scaled([0, 0], 0, 'log')).toEqual([0, 0]);
    expect(fractionText(0, 0, 'linear')).toBe('0.0000 of the peak');
  });
});
