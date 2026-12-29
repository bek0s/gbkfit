import { describe, expect, it } from 'vitest';
import { axesText, channelCoordinate, fitted, short, significant } from './format';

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

describe('a number of a readout', () => {
  it('has 3 digits, or is whole from 1000, with one minus sign', () => {
    expect(short(0.0123456)).toBe('0.0123');
    expect(short(1234.5)).toBe('1235');
    expect(short(-12.345)).toBe('−12.3');
    expect(short(-1234.4)).toBe('−1234');
  });
});

describe('the numbers of a few axes', () => {
  it('are one if all are the same', () => {
    expect(axesText([6, 6])).toBe('6');
    expect(axesText([114, 100])).toBe('114 × 100');
    expect(axesText([2, 2, 1])).toBe('2 × 2 × 1');
  });
});

describe('a number in a few characters', () => {
  it('has as many digits as fit', () => {
    expect(fitted(12.3456, 7)).toBe('12.3456');
    expect(fitted(12.3456, 5)).toBe('12.35');
    expect(fitted(0.123456, 4)).toBe('0.12');
    expect(fitted(-123456789, 6)).toBe('-1.2e8');
    expect(fitted(-1.6e-5, 5)).toBe('-2e-5');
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
