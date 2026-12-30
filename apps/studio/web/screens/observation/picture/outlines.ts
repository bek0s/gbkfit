import { regionLines, placeInPicture, type InRegions } from '@/entities/observation/regions';
import { slitOutline } from '@/entities/observation/slit';
import { skyOf, type SkyFrame } from '@/shared/lib/sky';
import type { Sampled } from './useSampled';

// The outlines of a slit or of regions, as paths relative to the centre of the field. `galaxy` is
// for the map of the galaxy, and `regions` is for the observed map of the regions.
export interface Outlines {
  galaxy?: string;
  regions?: string;
}

export function outlinesOf(
  isSlit: boolean,
  { slit, inRegions, field }: Sampled,
  // The pixels of the map of the regions on the sky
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

// The outline of one region, for the map of the regions
export const outlineOfRegion = (region: number, inRegions: InRegions, frame: SkyFrame): string =>
  regionLines(inRegions, region, placeInPicture(inRegions.pixels, frame));
