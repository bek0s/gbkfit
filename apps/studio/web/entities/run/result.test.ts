import { expect, test } from 'vitest';
import { errorsText, valueText } from './result';

test('a value has the digits of its error', () => {
  const text = (value: number | null, below: number | null, above = below) =>
    valueText({ value, error: below === null || above === null ? null : { below, above } });
  expect(text(476.0184, 0.012)).toBe('476.018');
  expect(text(149.7312, 0.13)).toBe('149.73');
  expect(text(476.0184, 0.12, 0.0123)).toBe('476.018');
  // A value has at least four digits
  expect(text(476.0184, 25)).toBe('476');
  expect(text(0.123456, 0.2)).toBe('0.1235');
  expect(text(476.0184, null)).toBe('476');
  expect(text(0, 0.012)).toBe('0');
  expect(text(1.234567e7, 1200)).toBe('1.23457e7');
  // The value is not finite
  expect(text(null, null)).toBe('–');
});

test('an error is of two digits, one each way if they differ', () => {
  const text = (value: number, below: number, above = below) =>
    errorsText({ value, error: { below, above } });
  expect(text(476.0184, 0.0123)).toBe(' ± 0.012');
  expect(text(476.0184, 0.0123, 0.045)).toBe(' −0.012 +0.045');
  expect(text(1.234567e7, 1200)).toBe(' ± 1.2e3');
  expect(errorsText({ value: 476.0184, error: null })).toBe('');
});
