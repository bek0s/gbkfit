// A stretch of the colours of a map over its range, as QFitsView has it.
import { useState } from 'react';

export interface Stretch {
  // The fraction of the range at the middle of the ramp: less is brighter
  middle: number;
  // The fraction of the range that the ramp spans about it: less is more
  // contrast, 0 is two colours. Values beyond it take the end colours.
  width: number;
}

export const UNSTRETCHED: Stretch = { middle: 0.5, width: 1 };

export const isStretched = ({ middle, width }: Stretch): boolean =>
  middle !== UNSTRETCHED.middle || width !== UNSTRETCHED.width;

// The fraction of the ramp at a fraction of the range
export function stretched(fraction: number, { middle, width }: Stretch): number {
  if (width > 0) return (fraction - middle) / width + 0.5;
  return fraction < middle ? 0 : 1;
}

// The stretch that a point of a map gives: x and y are the fractions of the
// map to its left and above it (null: it is outside). QFitsView does it so
// (dpuser 4.3: QFitsView/QFitsScroller.cpp, processMouseClick, and
// QFitsBuffers/QFitsBaseBuffer.cpp, calculateColortableScaling), in steps of
// 0.001 over 256 colours:
//
//   x, y   = the pointer over the width and the height of the view, x 1000
//   middle = (1000 - x) * 255 / 1000      (the colour at the middle)
//   width  = (1000 - y) * 255 * 2 / 1000  (the colours of the ramp)
//
// and the ramp goes from middle - width / 2 to middle + width / 2. One
// difference: QFitsView draws its colour bar with the high end at the left
// (QFitsWedge.cpp, resizeEvent), so its middle is under the pointer on the
// bar. Here the low end is at the left, so the middle is x, not 1 - x.
export function stretchAt(x: number, y: number): Stretch | null {
  if (x < 0 || x >= 1 || y < 0 || y >= 1) return null;
  return { middle: x, width: 2 * (1 - y) };
}

// A stretch and what changes it, as a map and its colour bar take them
export interface Stretching {
  stretch: Stretch;
  onStretch: (stretch: Stretch) => void;
}

// That of what a viewer shows, e.g. a channel or a moment, by its key. Each
// keeps its own while the viewer shows another.
export function useStretch(key: string): Stretching {
  const [stretches, setStretches] = useState<Record<string, Stretch>>({});
  return {
    stretch: stretches[key] ?? UNSTRETCHED,
    onStretch: (stretch) => setStretches((all) => ({ ...all, [key]: stretch })),
  };
}
