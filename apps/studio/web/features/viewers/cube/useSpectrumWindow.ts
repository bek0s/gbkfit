// The channels of a spectrum that are shown, and how they change.
import { useState } from 'react';
import type { Band } from '@/shared/plot/channels';

// The fewest channels shown
const LEAST = 8;

export interface SpectrumWindow {
  // Null: all of them
  shown: Band | null;
  first: number;
  last: number;
  whole: () => void;
  zoomTo: (band: Band) => void;
  // About a channel, which stays where it is, by a factor: above 1 in, below 1
  // out
  zoomAt: (channel: number, factor: number) => void;
  // Moved to have a channel in its middle, as wide
  reveal: (channel: number) => void;
}

export function useSpectrumWindow(nchannels: number): SpectrumWindow {
  const [zoomed, setZoomed] = useState<Band | null>(null);
  // Of a file that is written anew a cube can have fewer channels
  const shown = zoomed !== null && zoomed[1] < nchannels ? zoomed : null;
  const [first, last] = shown ?? [0, nchannels - 1];
  const width = last - first + 1;
  const showFrom = (channel: number, n: number) => {
    const start = Math.min(nchannels - n, Math.max(0, channel));
    setZoomed([start, start + n - 1]);
  };
  return {
    shown,
    first,
    last,
    whole: () => setZoomed(null),
    zoomTo: setZoomed,
    zoomAt: (channel, factor) => {
      const n = Math.min(nchannels, Math.max(LEAST, Math.round(width / factor)));
      if (n >= nchannels) setZoomed(null);
      else showFrom(Math.round(channel - ((channel - first) * n) / width), n);
    },
    reveal: (channel) => {
      if (shown !== null) showFrom(channel - Math.floor(width / 2), width);
    },
  };
}
