// The arrays of a cube or a map that a viewer shows, one at a time.
import { useState } from 'react';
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

// The layer chosen of those there are, or their data if they have not that one
export function useLayer(layers: Layer[]): [Layer, (key: Layer['key']) => void] {
  const [chosen, choose] = useState<Layer['key']>('data');
  return [layers.find(({ key }) => key === chosen) ?? layers[0], choose];
}
