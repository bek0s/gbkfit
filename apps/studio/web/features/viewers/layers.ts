// The arrays of a cube or a map that a viewer shows, one at a time.
import type { Viewed } from '@/entities/evaluation/queries';

// Its data, always the first, their errors or their mask
export interface Layer {
  key: 'data' | 'error' | 'mask';
  title: string;
  unit: string | null;
  // What it is an array of, and which one: of an item (null: the first)
  viewed: Viewed;
  item: string | null;
  kind: 'data' | 'model';
}
