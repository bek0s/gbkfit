// The name for a dataset of a file, e.g. NGC2403_cube for NGC2403.cube.fits
export function datasetNameOf(file: string): string {
  const stem = (file.split('/').pop() ?? '')
    .replace(/\.(fits|fit|fts)(\.gz)?$/i, '')
    .replace(/^prep_/, '')
    .replace(/[^A-Za-z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '');
  return stem || 'dataset';
}
