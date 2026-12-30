import { expect, test } from 'vitest';
import { isColumn, pastedValues } from './pasted';

const RADII = [0, 10, 20, 30];

test('more than one number is a column', () => {
  expect(isColumn(' 120\n')).toBe(false);
  expect(isColumn('1e-3')).toBe(false);
  expect(isColumn('120\n130')).toBe(true);
  expect(isColumn('120, 130')).toBe(true);
});

test('a column of values goes from the line it is pasted on', () => {
  expect(pastedValues('100\n120.5\n', 1, 4, RADII)).toEqual({
    values: [undefined, 100, 120.5, undefined],
  });
  // A file with a comment, a heading and the line ends of Windows
  expect(pastedValues('# rings\r\nVrot\r\n100\r\n−120\r\n', 0, 4, null)).toEqual({
    values: [100, -120, undefined, undefined],
  });
  // All values in one line
  expect(pastedValues('1, 2, 3, 4', 0, 4, RADII)).toEqual({ values: [1, 2, 3, 4] });
  expect(pastedValues('10 120', 0, 4, RADII)).toEqual({ values: [10, 120, undefined, undefined] });
});

test('radii and values go to the rings, by interpolation between them', () => {
  expect(pastedValues('R,V\n0,0\n10,100.1\n20,150\n30,160', 0, 4, RADII)).toEqual({
    values: [0, 100.1, 150, 160],
  });
  // The radii can be in any order. The rings outside of them keep their values.
  expect(pastedValues('25\t150\n5\t50', 3, 4, RADII)).toEqual({
    values: [undefined, 75, 125, undefined],
  });
});

test('what cannot be taken whole says why', () => {
  const problem = (text: string, from = 0, radii: number[] | null = RADII) =>
    (pastedValues(text, from, 4, radii) as { problem: string }).problem;
  expect(problem('1\n2\n3', 2)).toBe('3 values for the last 2: paste no more, or their radii too');
  expect(problem('1\nx\n3')).toBe('Not a number: x');
  expect(problem('radius')).toBe('No numbers');
  expect(problem('1 2 3\n4 5 6')).toBe(
    '3 columns: paste one of values, or two of radii and values',
  );
  expect(problem('1 2\n3')).toBe('Lines of different lengths');
  expect(problem('1 2\n3 4', 0, null)).toBe(
    'Two columns: these values have no radii, paste one column',
  );
  expect(problem('5 2\n5 4')).toBe('Two values at 5″');
  expect(problem('40 2\n50 4')).toBe('No ring from 40″ to 50″');
  // 103,4 is one number in some countries and two numbers in others
  expect(problem('103,4\n115,2')).toContain('Decimal commas');
  expect(problem('Vrot\n103,4\n115,2')).toContain('Decimal commas');
  expect(pastedValues('R,V\n0,4\n10,2', 0, 4, RADII)).toEqual({
    values: [4, 2, undefined, undefined],
  });
});
