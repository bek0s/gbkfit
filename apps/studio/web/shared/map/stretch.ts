// The stretch of the colours of a map, which works as in QFitsView.
import { useState } from 'react';

export interface Stretch {
  // Where in the range the middle colour of the ramp is, as a fraction of the range. A smaller
  // number gives more of the map the colours of the high end.
  middle: number;
  // The part of the range that the ramp covers, as a fraction, around the middle. A smaller number
  // gives more contrast, and 0 gives two colours. Values outside this part take the colour at the
  // end of the ramp.
  width: number;
}

export const UNSTRETCHED: Stretch = { middle: 0.5, width: 1 };

export const isStretched = ({ middle, width }: Stretch): boolean =>
  middle !== UNSTRETCHED.middle || width !== UNSTRETCHED.width;

// The place in the ramp, as a fraction, for a place in the range
export function stretched(fraction: number, { middle, width }: Stretch): number {
  if (width > 0) return (fraction - middle) / width + 0.5;
  return fraction < middle ? 0 : 1;
}

// The stretch that belongs to a point of a map; null if the point is outside the map. x and y are
// fractions of the map, from its left and its top. The rule comes from QFitsView (dpuser 4.3:
// QFitsView/QFitsScroller.cpp, processMouseClick, and QFitsBuffers/QFitsBaseBuffer.cpp,
// calculateColortableScaling). QFitsView works in steps of 0.001 and with 256 colours:
//
//   x, y   = the pointer over the width and the height of the view, x 1000
//   middle = (1000 - x) * 255 / 1000      (the colour at the middle)
//   width  = (1000 - y) * 255 * 2 / 1000  (the number of colours in the ramp)
//
// The ramp goes from middle - width / 2 to middle + width / 2. There is one difference. QFitsView
// draws its colour bar with the high end at the left (QFitsWedge.cpp, resizeEvent), so its middle
// is under the pointer on the bar. Here the low end is at the left, so the middle is at x.
export function stretchAt(x: number, y: number): Stretch | null {
  if (x < 0 || x >= 1 || y < 0 || y >= 1) return null;
  return { middle: x, width: 2 * (1 - y) };
}

// A stretch and the function that changes it, as a map and its colour bar take them
export interface Stretching {
  stretch: Stretch;
  onStretch: (stretch: Stretch) => void;
}

// The stretch of one of the maps of a viewer, by a key for the map, e.g. its channel or its moment.
// Each map keeps its stretch while the viewer shows another map.
export function useStretch(key: string): Stretching {
  const [stretches, setStretches] = useState<Record<string, Stretch>>({});
  return {
    stretch: stretches[key] ?? UNSTRETCHED,
    onStretch: (stretch) => setStretches((all) => ({ ...all, [key]: stretch })),
  };
}
