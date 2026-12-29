// The order of a table: by the values of one column, up (smallest first)
// or down
export interface Sort {
  column: string;
  down: boolean;
}

// The value of a row at a column that it sorts by (null: none, or not
// known yet)
export type SortValue = string | number | null;

// The keys of rows in the order of their values at the column sorted by;
// those of no value last, either way, and ties by key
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
