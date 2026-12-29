// Files the browser saves: one that the page made, or one of a URL.
import { csvText, type Cell } from './csv';

export function save(blob: Blob, name: string): void {
  const url = URL.createObjectURL(blob);
  download(url, name);
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

// It goes to the disk as it comes, as it can be large.
export function download(url: string, name: string): void {
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  document.body.appendChild(link);
  link.click();
  link.remove();
}

// Names joined into the name of a file, without what a file cannot have
export function fileNameOf(...names: (string | null | undefined | false)[]): string {
  return names
    .filter(Boolean)
    .join('-')
    .replace(/[^\w.-]+/g, '_');
}

export function saveCsv(rows: Cell[][], name: string): void {
  save(new Blob([csvText(rows)], { type: 'text/csv' }), `${fileNameOf(name)}.csv`);
}
