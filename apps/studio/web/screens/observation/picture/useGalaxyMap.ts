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

// The pixels across the map
const SIZE = 200;

// Those of the maps of the server
const QUANTITY_OF: Record<SeenQuantity, GalaxyQuantity> = {
  intensity: 'surface_brightness',
  velocity: 'velocity',
  dispersion: 'dispersion',
};

// The map of a quantity of the galaxy before the observation, over the same field
// as the observation: the last that was drawn. The test galaxy is moved itself; for
// a galaxy of the project that is moved, which stays where its parameters place it,
// the field is moved the other way.
export function useGalaxyMap({
  project,
  galaxy,
  field,
  width,
  moved,
  quantity,
}: {
  project: string;
  // null: none is drawn
  galaxy: DrawnGalaxy | null;
  field: Sampled['field'];
  // Of the field as shown (arcsec)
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
