// What is wrong with the results of fits, as the page says it.
import { expect, test } from 'vitest';
import { limitOf, warnedText, warningsOf, type FitResult, type FitWarning } from './result';

function resultOf(own: Partial<FitResult>, covariance: FitResult['solutions'][0]['covariance'] = null): FitResult {
  const free = { a: 5, b: 0 };
  return {
    params: { properties: { a: { min: 0, max: 10 }, b: { min: 0 } } },
    units: {},
    nevals: 1,
    time: 1,
    success: true,
    message: 'too many evaluations',
    evidence: null,
    posterior: null,
    bootstrap: null,
    solutions: [{ free, elements: free, chi2: 1, nresiduals: 1, nfitted: 1, reduced_chi2: 1, aic: 1, bic: 1, covariance }],
    ...own,
  };
}

test('what is wrong is what the library says', () => {
  const limits: FitWarning = { kind: 'limits', message: 'at a limit: b (min)', elements: ['b'] };
  const result = resultOf({ warnings: [{ kind: 'not_minimum', message: 'it stopped before a minimum', elements: [] }, limits] });
  expect(warnedText(warningsOf(result))).toBe('not at a minimum +1');
  // (of a range of one limit too)
  expect([limitOf(result, 'a'), limitOf(result, 'b')]).toEqual([null, 'min']);
  expect(warnedText(warningsOf(resultOf({ warnings: [] })))).toBe(null);
});

test('a result of an older version says what it kept', () => {
  const result = resultOf({ success: false }, { unconstrained: ['a'], at_bounds: ['b'] });
  expect(warningsOf(result).map(({ kind }) => kind)).toEqual(['not_converged', 'unconstrained', 'limits']);
  expect(limitOf(result, 'b')).toBe('min');
  expect(warningsOf(resultOf({}))).toEqual([]);
});
