import { useState } from 'react';
import type { KeptZoom } from '@/shared/map/useZoom';
import type { Orientation } from './content';

// The field that all the maps show. Its width is a fraction of the whole map. Its middle is kept
// for each orientation, also as fractions of the map.
interface Field {
  side: number;
  middles: Partial<Record<Orientation, [number, number]>>;
}

const MIDDLE = [0.5, 0.5];

// Returns the zoom of the maps of an orientation. At first the whole map is shown. A zoom on one
// map zooms all of them, and moves only those of the same orientation.
export function useField(): (orientation: Orientation) => KeptZoom {
  const [field, setField] = useState<Field | null>(null);
  return (orientation) => {
    const [cx, cy] = field?.middles[orientation] ?? MIDDLE;
    return {
      view: field && { side: field.side, cx, cy },
      onView: (view) =>
        setField(
          (was) =>
            view && {
              side: view.side,
              middles: { ...was?.middles, [orientation]: [view.cx, view.cy] },
            },
        ),
    };
  };
}
