// Numbers that the user pastes into the table of a parameter with several values (see ValuesTable),
// from a file or a spreadsheet. One column, or one line, has values for the elements from the
// pasted one on. Two columns have radii and values. The rings at these radii get the values, and
// the rings between them get interpolated ones. Either everything that was pasted is used, or
// nothing with a message that says why.
import { significant } from '@/shared/lib/format';
import { resample } from './resample';

// The value for each element, undefined for an element that keeps its value; or the reason why the
// text cannot be used
type Pasted = { values: (number | undefined)[] } | { problem: string };

// Tells the user what can be pasted
export const PASTE_NOTE =
  'A column can be pasted: values, from this line down; or radii and values, read between the radii (the rings outside them stay)';

// Whether a text has more than one number. The box of a value handles a single number itself.
export function isColumn(text: string): boolean {
  return /\S[\s,;]+\S/.test(text.trim());
}

// The values from a pasted text. `from` is the index of the element that the user pasted on, and
// `size` is the number of elements. `radii` are those of the rings, null if the elements are not
// rings.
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

// The numbers in a text, line by line. Empty lines, comments (#) and everything before the first
// numbers are skipped, e.g. the names of the columns.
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
  // Lines such as '12,5' without a heading of two names can mean one number or two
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
  // Remove the rounding errors of the interpolation
  return {
    values: radii.map((radius, i) =>
      radius >= low && radius <= high ? Number(between[i].toPrecision(12)) : undefined,
    ),
  };
}
