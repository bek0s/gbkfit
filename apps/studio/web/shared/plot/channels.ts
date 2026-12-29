// Where the channels of a spectrum are on its plot, for what is drawn over it
// (see SpectrumPlot).
import { createContext, useContext } from 'react';

// The first and the last of some channels
export type Band = [first: number, last: number];

export interface ChannelPlaces {
  // Those shown
  shown: Band;
  // Of the plot (px)
  width: number;
  height: number;
  // The middle of a channel, or a place between two
  xOf: (channel: number) => number;
  // The edges of a band, on the plot
  edgesOf: (band: Band) => [left: number, right: number];
  yOf: (value: number) => number;
  // The channel shown nearest to a place on the screen
  channelAt: (clientX: number) => number;
}

export const ChannelPlacesContext = createContext<ChannelPlaces | null>(null);

export function useChannelPlaces(): ChannelPlaces {
  const places = useContext(ChannelPlacesContext);
  if (places === null) throw new Error('a mark of a spectrum is not on its plot');
  return places;
}
