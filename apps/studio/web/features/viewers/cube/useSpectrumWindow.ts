// The channels that the plot of a spectrum shows, and the actions that change them.
import { useState } from 'react';
import type { Band } from '@/shared/plot/channels';

// The smallest number of channels in the plot
const LEAST = 8;

export interface SpectrumWindow {
  // Null for all channels
  shown: Band | null;
  first: number;
  last: number;
  whole: () => void;
  zoomTo: (band: Band) => void;
  // Zoom about a channel, which stays at its place in the plot. A factor above 1 zooms in, and a
  // factor below 1 zooms out.
  zoomAt: (channel: number, factor: number) => void;
  // Move the window, without a change of its width, so that a channel is in its middle
  reveal: (channel: number) => void;
}

export function useSpectrumWindow(nchannels: number): SpectrumWindow {
  const [zoomed, setZoomed] = useState<Band | null>(null);
  // If the file is written again with fewer channels, the zoom is dropped.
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
