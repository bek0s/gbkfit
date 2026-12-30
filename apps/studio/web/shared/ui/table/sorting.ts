// The order of a table: the column that it is sorted by, and whether the highest value comes first
export interface Sort {
  column: string;
  down: boolean;
}

// The value that a row is sorted by; null if there is none or it is not known yet
export type SortValue = string | number | null;

// The keys of the rows, sorted by the values of one column. Rows without a value always come last.
// Rows with equal values are sorted by their key.
export function sortedKeys(
  keys: readonly string[],
  values: Readonly<Record<string, Readonly<Record<string, SortValue>>>>,
  { column, down }: Sort,
): string[] {
  const valueOf = (key: string) => values[key]?.[column] ?? null;
  return [...keys].sort((a, b) => {
    const [x, y] = [valueOf(a), valueOf(b)];
    if (x === null || y === null) return x === y ? byText(a, b) : x === null ? 1 : -1;
    const order =
      typeof x === 'number' && typeof y === 'number' ? x - y : byText(String(x), String(y));
    return (down ? -order : order) || byText(a, b);
  });
}

const byText = (a: string, b: string) =>
  a.localeCompare(b, undefined, { numeric: true, sensitivity: 'base' });
