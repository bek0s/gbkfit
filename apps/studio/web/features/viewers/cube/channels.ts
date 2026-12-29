// How a viewer of a cube says where its channels are.
import { channelCoordinate, readable } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import type { CubeSpectrum } from '../reads';

// The first and the last of some channels
export type Band = [first: number, last: number];

export interface ChannelTexts {
  // The coordinate of a channel, e.g. '1420 km/s' (undefined: not known)
  coordinate: (channel: number) => string | undefined;
  // Its number, from 0 as those of pixels are, and its coordinate
  channel: (channel: number) => string;
  // Those of a band, or else its channels
  band: (band: Band) => string;
}

export function channelTexts(spectrum: CubeSpectrum | undefined): ChannelTexts {
  const unit = unitText(spectrum?.unit);
  const at = (channel: number) =>
    spectrum?.spectral ? channelCoordinate(spectrum.spectral, channel) : undefined;
  const coordinate = (channel: number) => {
    const value = at(channel);
    return value === undefined ? undefined : `${readable(value, 4)} ${unit}`;
  };
  return {
    coordinate,
    channel: (channel) => [channel, coordinate(channel)].filter((x) => x !== undefined).join(', '),
    band: ([first, last]) => {
      const [a, b] = [at(first), at(last)];
      return a === undefined || b === undefined
        ? `channels ${first}–${last}`
        : `${readable(Math.min(a, b), 4)}–${readable(Math.max(a, b), 4)} ${unit}`;
    },
  };
}
