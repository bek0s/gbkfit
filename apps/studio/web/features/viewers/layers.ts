// The layers of a cube or a map in a viewer: its data, its errors and its mask. The viewer shows
// one at a time.
import { useState } from 'react';
import type { Viewed } from '@/entities/evaluation/queries';

// The first layer is always the data.
export interface Layer {
  key: 'data' | 'error' | 'mask';
  title: string;
  unit: string | null;
  // The array of the layer: the model or the dataset that has it, the item in this, and the kind of
  // array. `item` is null for the first item.
  viewed: Viewed;
  item: string | null;
  kind: 'data' | 'model';
}

// The chosen layer. If the viewer has no such layer, e.g. no mask, the data are shown.
export function useLayer(layers: Layer[]): [Layer, (key: Layer['key']) => void] {
  const [chosen, choose] = useState<Layer['key']>('data');
  return [layers.find(({ key }) => key === chosen) ?? layers[0], choose];
}
