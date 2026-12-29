import { useDefs } from '@/entities/library/queries';
import { titleOf } from '@/entities/library/schema';

// The library's title of a type of dataset, as "Pixel spectra (cube)"; null of none
export function useDatasetTitle(type: unknown): string | null {
  const defs = useDefs();
  return typeof type === 'string' ? titleOf(defs, 'dataset', type) : null;
}
