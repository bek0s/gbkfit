import { useDefs } from '@/entities/library/queries';
import { titleOf } from '@/entities/library/schema';

// The title of a type of dataset from the library, e.g. "Pixel spectra (cube)"; null if there is no
// type
export function useDatasetTitle(type: unknown): string | null {
  const defs = useDefs();
  return typeof type === 'string' ? titleOf(defs, 'dataset', type) : null;
}
