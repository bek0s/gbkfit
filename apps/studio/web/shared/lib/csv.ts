// Tables as the text of CSV files.

// A cell: a text or a number (null, or not finite: blank)
export type Cell = string | number | null;

// The CSV of rows of cells, the first the titles of the columns: numbers in
// full precision, a text that has a comma, a quote or a line break quoted
export function csvText(rows: Cell[][]): string {
  return rows.map((row) => `${row.map(cellText).join(',')}\n`).join('');
}

function cellText(cell: Cell): string {
  if (cell === null || (typeof cell === 'number' && !Number.isFinite(cell))) return '';
  const text = String(cell);
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}
