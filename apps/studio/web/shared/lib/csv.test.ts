import { expect, test } from 'vitest';
import { csvText } from './csv';

test('numbers are in full precision, blank where there is none', () => {
  expect(
    csvText([
      ['name', 'value'],
      ['a', 0.1 + 0.2],
      ['b', null],
      ['c', NaN],
      ['d', 1.5e-12],
    ]),
  ).toBe('name,value\na,0.30000000000000004\nb,\nc,\nd,1.5e-12\n');
});

test('a text that would break its row is quoted', () => {
  expect(csvText([['a, b', 'the "best"', 'plain']])).toBe('"a, b","the ""best""",plain\n');
});
