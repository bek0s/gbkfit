import { describe, expect, it } from 'vitest';
import { ticks, tickText } from './ticks';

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
