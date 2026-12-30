// The texts that say where the channels of a cube are.
import { channelCoordinate, readable } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import type { Band } from '@/shared/plot/channels';
import type { SpectrumOfCube } from '../reads';

export interface ChannelTexts {
  // The coordinate of a channel, e.g. '1420 km/s'; undefined if it is not known
  coordinate: (channel: number) => string | undefined;
  // The number of a channel, counted from 0 like the pixels, with its coordinate
  channel: (channel: number) => string;
  // The coordinates of the ends of a band, or the numbers of its channels if the coordinates are
  // not known
  band: (band: Band) => string;
}

export function channelTexts(spectrum: SpectrumOfCube | undefined): ChannelTexts {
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
