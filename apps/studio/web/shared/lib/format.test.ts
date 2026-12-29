import { describe, expect, it } from 'vitest';
import { channelCoordinate, fitted, significant, tickText, ticks } from './format';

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

describe('the ticks of an axis', () => {
  it('are two at least', () => {
    expect(ticks(-2.1, 2.1, 2)).toEqual([-2, 0, 2]);
    expect(ticks(5, 5, 2)).toEqual([5]);
  });

  it('have as many digits as tell them apart', () => {
    const texts = (low: number, high: number, count: number) =>
      ticks(low, high, count).map((value, _, all) => tickText(value, all));
    expect(texts(1410, 1510, 4)).toEqual(['1425', '1450', '1475', '1500']);
    expect(texts(-0.4, 0.2, 4)).toEqual(['−0.4', '−0.2', '0', '0.2']);
    expect(texts(102.0001, 102.0004, 3)).toEqual(['102.0001', '102.0002', '102.0003', '102.0004']);
    expect(tickText(0.001, [0.001, 0.01, 0.1])).toBe('0.001');
  });
});
