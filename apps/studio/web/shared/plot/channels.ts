// The places of the channels on the plot of a spectrum, for the marks over the plot (see
// SpectrumPlot).
import { createContext, useContext } from 'react';

// The first and the last channel of a band
export type Band = [first: number, last: number];

export interface ChannelPlaces {
  // The channels that the plot shows
  shown: Band;
  // The size of the plot (px)
  width: number;
  height: number;
  // The x of the middle of a channel, or of a place between two channels
  xOf: (channel: number) => number;
  // The x of the outer edges of a band, within the plot
  edgesOf: (band: Band) => [left: number, right: number];
  yOf: (value: number) => number;
  // The shown channel nearest to a place on the screen
  channelAt: (clientX: number) => number;
}

export const ChannelPlacesContext = createContext<ChannelPlaces | null>(null);

export function useChannelPlaces(): ChannelPlaces {
  const places = useContext(ChannelPlacesContext);
  if (places === null) throw new Error('a mark of a spectrum is not on its plot');
  return places;
}
