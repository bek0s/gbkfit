import { regionLines, placeInPicture, type InRegions } from '@/entities/observation/regions';
import { slitOutline } from '@/entities/observation/slit';
import { skyOf, type SkyFrame } from '@/shared/lib/sky';
import type { Sampled } from './useSampled';

// The lines of where an observation measures, as paths about the centre of its
// field: over the map of the galaxy, those of a slit or of the regions; over the map
// of the regions, theirs
export interface Outlines {
  galaxy?: string;
  regions?: string;
}

export function outlinesOf(
  isSlit: boolean,
  { slit, inRegions, field }: Sampled,
  // Of the map of the regions
  frame: SkyFrame | undefined,
): Outlines {
  if (isSlit) return { galaxy: slit ? slitOutline(slit) : '' };
  if (!inRegions || !field || !frame) return {};
  const [x0, y0] = field.centre;
  const onSky = ([i, j]: [number, number]): [number, number] => {
    const [x, y] = skyOf([i - 0.5, j - 0.5], frame);
    return [x - x0, y - y0];
  };
  return {
    galaxy: regionLines(inRegions, null, onSky),
    regions: regionLines(inRegions, null, placeInPicture(inRegions.pixels, frame)),
  };
}

// The lines of one of the regions, over their map
export const outlineOfRegion = (region: number, inRegions: InRegions, frame: SkyFrame): string =>
  regionLines(inRegions, region, placeInPicture(inRegions.pixels, frame));
