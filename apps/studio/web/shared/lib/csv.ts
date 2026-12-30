// Tables as the text of CSV files.

// A cell of a table. A cell of null, or of a number that is not finite, is left blank.
export type CsvCell = string | number | null;

// The CSV text of a table whose first row holds the titles of the columns. Numbers are written in
// full precision. A text with a comma, a quote or a line break is put in quotes.
export function csvText(rows: CsvCell[][]): string {
  return rows.map((row) => `${row.map(cellText).join(',')}\n`).join('');
}

function cellText(cell: CsvCell): string {
  if (cell === null || (typeof cell === 'number' && !Number.isFinite(cell))) return '';
  const text = String(cell);
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}
