// A name for a dataset of a file, as NGC2403 of NGC2403.cube.fits, not one of those taken
export function suggestName(file: string, taken: string[]): string {
  const stem = (file.split('/').pop() ?? '')
    .replace(/\.(fits|fit|fts)(\.gz)?$/i, '')
    .replace(/^prep_/, '')
    .replace(/[^A-Za-z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '');
  const base = stem || 'dataset';
  if (!taken.includes(base)) return base;
  for (let n = 2; ; n++) if (!taken.includes(`${base}_${n}`)) return `${base}_${n}`;
}
