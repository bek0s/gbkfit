import { expect, test } from 'vitest';
import type { EvaluatedItem } from '@/shared/api/contract';
import { differenceOf, modeOf, residualRange, rmsText } from './residuals';

test('a residual is the data minus the model, kept with both', () => {
  const [data, model] = [Float32Array.of(5, NaN, 1), Float32Array.of(3, 2, 4)];
  const residual = differenceOf(data, model)!;
  expect([...residual]).toEqual([2, NaN, -3]);
  expect(differenceOf(data, model)).toBe(residual);
  expect([...differenceOf(data, Float32Array.of(5, 5, 5))!]).toEqual([0, NaN, -4]);
});

test('maps of different sizes have no residual', () => {
  expect(differenceOf(Float32Array.of(1, 2), Float32Array.of(1, 2, 3))).toBeUndefined();
});

test('the colours of residuals are centred on 0, as wide as those of the data', () => {
  expect(residualRange('difference', [100, 300])).toEqual([-100, 100]);
  expect(residualRange('difference', [7, 7])).toEqual([-1, 1]);
  expect(residualRange('difference', null)).toBeNull();
  expect(residualRange('sigma', null)).toEqual([-5, 5]);
});

test('the rms leaves out blank pixels, and has a unit only in σ', () => {
  const values = Float32Array.of(3, NaN, -4, Infinity);
  expect(rmsText(values, 'sigma')).toBe('rms 3.5σ');
  expect(rmsText(values, 'difference')).toBe('rms 3.5');
  expect(rmsText(Float32Array.of(NaN), 'sigma')).toBeUndefined();
  expect(rmsText(undefined, 'sigma')).toBeUndefined();
});

test('data without errors have no residuals in σ', () => {
  const item = (kinds: string[]) => ({ kinds }) as EvaluatedItem;
  expect(modeOf(item(['data', 'model', 'residual']), 'sigma')).toBe('difference');
  expect(modeOf(item(['data', 'error', 'model', 'residual', 'wresidual']), 'sigma')).toBe('sigma');
});
