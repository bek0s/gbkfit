// What is wrong with the results of fits, as the page says it.
import { expect, test } from 'vitest';
import {
  limitOf,
  rawErrorOf,
  unmovedOf,
  valueText,
  warnedText,
  warningsOf,
  type FitResult,
  type FitWarning,
} from './result';

function resultOf(
  own: Partial<FitResult>,
  covariance: FitResult['solutions'][0]['covariance'] = null,
): FitResult {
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
    solutions: [
      {
        free,
        elements: free,
        chi2: 1,
        nresiduals: 1,
        nfitted: 1,
        reduced_chi2: 1,
        aic: 1,
        bic: 1,
        covariance,
      },
    ],
    ...own,
  };
}

test('what is wrong is what the library says', () => {
  const limits: FitWarning = { kind: 'limits', message: 'at a limit: b (min)', elements: ['b'] };
  const result = resultOf({
    warnings: [
      { kind: 'not_minimum', message: 'it stopped before a minimum', elements: [] },
      limits,
    ],
  });
  expect(warnedText(warningsOf(result))).toBe('not at a minimum +1');
  // (of a range of one limit too)
  expect([limitOf(result, 'a'), limitOf(result, 'b')]).toEqual([null, 'min']);
  expect(warnedText(warningsOf(resultOf({ warnings: [] })))).toBe(null);
});

test('the error of independent pixels is told where it is another', () => {
  const covariance = { std: { a: 3, b: 1 }, raw_std: { a: 0.1, b: 0.99 } };
  expect(rawErrorOf(resultOf({}, covariance), 'a')).toBe(0.1);
  expect(rawErrorOf(resultOf({}, covariance), 'b')).toBe(null);
  expect(rawErrorOf(resultOf({}, { std: { a: 3 } }), 'a')).toBe(null);
  expect(
    rawErrorOf(
      resultOf({ bootstrap: { nsamples: 9, nfailed: 0, std: { a: 2 } } }, covariance),
      'a',
    ),
  ).toBe(null);
});

test('a value has the digits of its error', () => {
  const text = (value: number, below: number | null, above = below) =>
    valueText({ value, below, above });
  expect(text(476.0184, 0.012)).toBe('476.018');
  expect(text(149.7312, 0.13)).toBe('149.73');
  expect(text(476.0184, 0.12, 0.0123)).toBe('476.018');
  // (at least four)
  expect(text(476.0184, 25)).toBe('476');
  expect(text(0.123456, 0.2)).toBe('0.1235');
  expect(text(476.0184, null)).toBe('476');
  expect(text(0, 0.012)).toBe('0');
  expect(text(1.234567e7, 1200)).toBe('1.23457e7');
});

test('a value that did not move is one still at its start, while others are not', () => {
  const started = (a: number, b: number) =>
    resultOf(
      { params: { properties: { a: { value: a, min: 0, max: 10 }, b: { value: b, min: 0 } } } },
      { std: { a: 1, b: 1 } },
    );
  // (the best fit is at a = 5 and b = 0; near its start is not at it)
  expect([...unmovedOf(started(5, 1))]).toEqual(['a']);
  expect([...unmovedOf(started(5.001, 1))]).toEqual([]);
  expect([...unmovedOf(started(5, 0))]).toEqual([]);
});

test('a result of an older version says what it kept', () => {
  const result = resultOf({ success: false }, { unconstrained: ['a'], at_bounds: ['b'] });
  expect(warningsOf(result).map(({ kind }) => kind)).toEqual([
    'not_converged',
    'unconstrained',
    'limits',
  ]);
  expect(limitOf(result, 'b')).toBe('min');
  expect(warningsOf(resultOf({}))).toEqual([]);
});
