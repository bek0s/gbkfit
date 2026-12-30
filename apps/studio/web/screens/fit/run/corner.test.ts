import { expect, test } from 'vitest';
import { BINS, cornerOf } from './corner';

const indexed = (n: number, of: (i: number) => number) =>
  Float64Array.from({ length: n }, (_, i) => of(i));
const total = (counts: Uint32Array) => counts.reduce((sum, count) => sum + count, 0);

test('evenly spread samples fill their bins alike, but for the few at the ends', () => {
  const { histograms } = cornerOf([indexed(28_000, (i) => i)]);
  const [{ counts, most }] = histograms;
  expect(counts).toHaveLength(BINS);
  expect(total(counts) / 28_000).toBeCloseTo(0.994, 3);
  expect(most - Math.min(...counts)).toBeLessThanOrEqual(1);
});

test('a few far samples do not squeeze the others into one bin', () => {
  const { histograms } = cornerOf([indexed(1000, (i) => (i < 2 ? 1e9 : i % 100))]);
  expect(histograms[0].counts.filter((count) => count > 0).length).toBe(BINS);
});

test('a pair has the parameter before it along its rows, and its own from row to row', () => {
  // The second parameter goes up only at the end of the first
  const n = 1000;
  const { pairs } = cornerOf([indexed(n, (i) => i), indexed(n, (i) => (i < n - 100 ? 0 : 1))]);
  expect(pairs.map((before) => before.length)).toEqual([0, 1]);
  const { counts } = pairs[1][0];
  const lowest = counts.subarray(0, BINS);
  expect(lowest[0]).toBeGreaterThan(0);
  expect(lowest[BINS - 1]).toBe(0);
});

test('a sample outside the bins of one parameter is in no pair of it', () => {
  const n = 1000;
  const { histograms, pairs } = cornerOf([indexed(n, (i) => i), indexed(n, (i) => (i * 7) % n)]);
  const inBoth = total(pairs[1][0].counts);
  expect(inBoth).toBeLessThan(total(histograms[0].counts));
  expect(inBoth).toBeGreaterThan(0.98 * n);
});

test('samples that are all the same are in one bin', () => {
  const { histograms } = cornerOf([indexed(50, () => 3)]);
  expect(histograms[0].counts[0]).toBe(50);
  expect(histograms[0].most).toBe(50);
});
