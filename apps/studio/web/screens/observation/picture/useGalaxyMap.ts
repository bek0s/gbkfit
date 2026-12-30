import { useMemo } from 'react';
import { LEAST_LIGHT, whereBright } from '@/entities/evaluation/light';
import { galaxyMapOf, useGalaxyMaps } from '@/entities/galaxy/queries';
import type { GalaxyQuantity } from '@/shared/api/contract';
import { frameAbout } from '@/shared/lib/sky';
import { useLast, useLastAnswer } from '@/shared/lib/useLast';
import type { SeenQuantity } from './quantities';
import type { SkyMap } from './skyMap';
import type { DrawnGalaxy, Offset } from './useGalaxyShown';
import type { Sampled } from './useSampled';

// The number of pixels along each side of the map
const SIZE = 200;

// The names of the quantities on the server
const QUANTITY_OF: Record<SeenQuantity, GalaxyQuantity> = {
  intensity: 'surface_brightness',
  velocity: 'velocity',
  dispersion: 'dispersion',
};

// The last map of a quantity of the galaxy before the observation, over the same field as the
// observation. A drag of the test galaxy changes its own position. A galaxy of the project stays
// where its parameters place it, and the field is moved in the opposite direction instead.
export function useGalaxyMap({
  project,
  galaxy,
  field,
  width,
  moved,
  quantity,
}: {
  project: string;
  // null if no galaxy is drawn
  galaxy: DrawnGalaxy | null;
  field: Sampled['field'];
  // The width of the field that is shown (arcsec)
  width: number;
  moved: Offset;
  quantity: SeenQuantity;
}): { map: SkyMap | undefined; isStale: boolean } {
  const [x, y] = field?.centre ?? [0, 0];
  const { data, isStale } = useLastAnswer(
    useGalaxyMaps(
      field && galaxy
        ? {
            project,
            content: galaxy.options,
            values: galaxy.properties,
            view: 'sky',
            size: SIZE,
            field_width: width,
            centre: [x - moved[0], y - moved[1]],
          }
        : null,
    ),
  );
  const map = useMemo((): SkyMap | undefined => {
    const values = data && galaxyMapOf(data, QUANTITY_OF[quantity]);
    if (!values) return undefined;
    const isLight = quantity === 'intensity';
    return {
      values: isLight
        ? values
        : whereBright(values, galaxyMapOf(data, 'surface_brightness'), LEAST_LIGHT.observed),
      nx: data.size,
      ny: data.size,
      frame: frameAbout([x, y], data.pixel_scale, [data.size, data.size]),
      colours: quantity === 'velocity' ? (data.systemic_velocity ?? 'median') : 'sequential',
      zero: isLight,
      unit: isLight ? '' : 'km/s',
    };
  }, [data, quantity, x, y]);
  return { map: useLast(map), isStale };
}
