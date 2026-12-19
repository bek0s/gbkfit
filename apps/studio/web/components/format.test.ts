import { describe, expect, it } from 'vitest';
import { channelCoordinate, significant } from './format';

describe('numbers to a few significant digits', () => {
  it('are written plainly, or with an exponent when very small or large', () => {
    expect(significant(0.0649123, 3)).toBe('0.0649');
    expect(significant(1234.5, 3)).toBe('1230');
    expect(significant(4.9135e-6, 3)).toBe('4.91e-6');
    expect(significant(-0.0005, 3)).toBe('-5e-4');
    expect(significant(2.5e7, 3)).toBe('2.5e7');
    expect(significant(0, 3)).toBe('0');
  });
});

describe('the coordinates of channels', () => {
  it('are 0 where only a residue of their arithmetic is left', () => {
    const axis = [-113, -56.5, -4.005e-11, 56.5, 113];
    expect(channelCoordinate(axis, 2)).toBe(0);
    expect(channelCoordinate(axis, 3)).toBe(56.5);
    expect(channelCoordinate([1e-12], 0)).toBe(1e-12);
    expect(channelCoordinate(axis, 9)).toBeUndefined();
  });
});
