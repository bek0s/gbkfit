import { useState } from 'react';
import type { KeptZoom } from '@/shared/map/useZoom';
import type { Orientation } from './content';

// What the maps of the views show, one field for all: its width, as a fraction of the whole,
// and its middle in the maps of each orientation, as fractions of the map
interface Field {
  side: number;
  middles: Partial<Record<Orientation, [number, number]>>;
}

const MIDDLE = [0.5, 0.5];

// The part shown of the maps of an orientation, at first the whole. A map that is zoomed
// zooms them all, and moves those of its orientation.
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
