// Numbers pasted into the values of a parameter of several (see
// ValuesTable), from a file or a spreadsheet: a column of values (or a
// line of them), which go to the elements from the one it is pasted on;
// or two columns, radii and values, which go to the rings at those radii,
// and to those between them by linear interpolation. Never a part of what
// is pasted: all of it is taken, or it says why not.
import { significant } from '@/shared/lib/format';
import { resample } from './resample';

// A value for each element (undefined: it stays as it is), or what is
// wrong
type Pasted = { values: (number | undefined)[] } | { problem: string };

// What can be pasted, for people
export const PASTE_NOTE =
  'A column can be pasted: values, from this line down; or radii and values, read between the radii (the rings outside them stay)';

// Whether a text is more than one number, which its box takes itself
export function isColumn(text: string): boolean {
  return /\S[\s,;]+\S/.test(text.trim());
}

// The values that a text gives to a number of elements, pasted on one of
// them (from), of rings at these radii (null: they are not of rings)
export function pastedValues(
  text: string,
  from: number,
  size: number,
  radii: number[] | null,
): Pasted {
  const table = numbersOf(text);
  if (!Array.isArray(table)) return table;
  const columns = table.length === 1 ? 1 : table[0].length;
  if (columns === 1) return inOrder(table.flat(), from, size);
  if (columns > 2)
    return { problem: `${columns} columns: paste one of values, or two of radii and values` };
  if (radii === null)
    return { problem: 'Two columns: these values have no radii, paste one column' };
  return atRadii(table as [number, number][], radii);
}

// The numbers of a text, by its lines: without empty lines, comments (#)
// and the lines before the first numbers (e.g. the names of the columns)
function numbersOf(text: string): number[][] | { problem: string } {
  const lines = text
    .split(/\r?\n/)
    .map((line) => line.replace(/#.*/, '').trim())
    .filter(Boolean);
  const table = lines.map((line) =>
    line
      .split(/[\s,;]+/)
      .filter(Boolean)
      .map((word) => ({ word, number: Number(word.replace('−', '-')) })),
  );
  const first = table.findIndex((line) => line.every(({ number }) => Number.isFinite(number)));
  if (first < 0) return { problem: 'No numbers' };
  // (e.g. '12,5' alone on each line, under no two names)
  if (
    lines.slice(first).every((line) => /^[-−]?\d+,\d+$/.test(line)) &&
    !lines[first - 1]?.includes(',')
  ) {
    return {
      problem:
        'Decimal commas, or two columns? Paste decimal points, or columns set apart by spaces',
    };
  }
  const rows = table.slice(first);
  const wrong = rows.flat().find(({ number }) => !Number.isFinite(number));
  if (wrong) return { problem: `Not a number: ${wrong.word}` };
  if (rows.some((row) => row.length !== rows[0].length))
    return { problem: 'Lines of different lengths' };
  return rows.map((row) => row.map(({ number }) => number));
}

function inOrder(values: number[], from: number, size: number): Pasted {
  const room = size - from;
  if (values.length > room)
    return {
      problem: `${values.length} values for ${room === size ? 'the' : 'the last'} ${room}: paste no more, or their radii too`,
    };
  return { values: Array.from({ length: size }, (_, i) => values[i - from]) };
}

function atRadii(pairs: [number, number][], radii: number[]): Pasted {
  const sorted = [...pairs].sort((a, b) => a[0] - b[0]);
  const at = sorted.map(([radius]) => radius);
  const twice = at.find((radius, i) => radius === at[i - 1]);
  if (twice !== undefined) return { problem: `Two values at ${twice}″` };
  const [low, high] = [at[0], at[at.length - 1]];
  if (!radii.some((radius) => radius >= low && radius <= high))
    return { problem: `No ring from ${significant(low, 4)}″ to ${significant(high, 4)}″` };
  const between = resample(
    sorted.map(([, value]) => value),
    radii.length,
    at,
    radii,
  );
  // (the rounding of the interpolation is not a digit of the value)
  return {
    values: radii.map((radius, i) =>
      radius >= low && radius <= high ? Number(between[i].toPrecision(12)) : undefined,
    ),
  };
}
