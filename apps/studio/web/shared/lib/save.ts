// Files that the browser saves on the user's computer.
import { csvText, type CsvCell } from './csv';

// Save a file that the page has made
export function save(blob: Blob, name: string): void {
  const url = URL.createObjectURL(blob);
  download(url, name);
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

// Save a file from a URL. The browser writes the file to the disk while the file arrives, so a
// large file does not fill the memory.
export function download(url: string, name: string): void {
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  document.body.appendChild(link);
  link.click();
  link.remove();
}

// The name of a file, made of several names, with a _ in place of the characters that a file name
// cannot have
export function fileNameOf(...names: (string | null | undefined | false)[]): string {
  return names
    .filter(Boolean)
    .join('-')
    .replace(/[^\w.-]+/g, '_');
}

export function saveCsv(rows: CsvCell[][], name: string): void {
  save(new Blob([csvText(rows)], { type: 'text/csv' }), `${fileNameOf(name)}.csv`);
}
