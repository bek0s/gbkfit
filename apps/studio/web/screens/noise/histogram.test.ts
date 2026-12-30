import { describe, expect, it } from 'vitest';
import { histogramOf } from './histogram';

const evenly = (from: number, to: number, step: number) =>
  Float32Array.from({ length: Math.round((to - from) / step) + 1 }, (_, i) => from + i * step);

describe('the histogram of values about 0', () => {
  it('reaches four dispersions on either side, with a bin about 0', () => {
    const { middles, counts, width } = histogramOf(Float32Array.of(0, 0.1, -7.9, 9), 2, null);
    expect(middles).toHaveLength(33);
    expect(middles[16]).toBeCloseTo(0);
    expect(middles[0]).toBeCloseTo(-middles[32]);
    expect(middles[32] + width / 2).toBeCloseTo(8);
    expect([counts[0], counts[16]]).toEqual([1, 2]);
    // The value 9 is outside all bins
    expect(counts.reduce((sum, count) => sum + count)).toBe(3);
  });

  it('has as many of values a step apart in every bin', () => {
    // A width of two steps is nearest to the usual width of a bin
    const { counts, width } = histogramOf(evenly(-60, 60, 1), 10, 1);
    expect(width).toBe(2);
    expect(new Set(counts)).toEqual(new Set([2]));
  });

  it('has a bin for each of values farther apart than a bin is wide', () => {
    const { middles, counts, width } = histogramOf(Float32Array.of(-1.5, 0.5, 0.5, 2.5), 1, 2);
    expect(width).toBe(2);
    expect(middles).toEqual([-3.5, -1.5, 0.5, 2.5]);
    expect(counts).toEqual([0, 1, 2, 1]);
  });
});
