import { useMemo } from 'react';
import { useGalaxyRender } from '@/shared/api/queries';
import { frameAbout } from '@/shared/lib/sky';
import { useLast } from '@/shared/lib/useLast';
import type { Quantity } from './quantities';
import { FAINT, whereBright, type SkyMap } from './skyMap';
import type { DrawnGalaxy, Offset } from './useGalaxyShown';
import type { Sampled } from './useSampled';

// The pixels across the map
const SIZE = 200;

// The name of the map of each quantity in a render of a galaxy
const RENDERED: Record<Quantity, string> = {
  intensity: 'light',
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
  quantity: Quantity;
}): { map: SkyMap | undefined; isFailed: boolean } {
  const [x, y] = field?.centre ?? [0, 0];
  const { data, isError } = useGalaxyRender(
    project,
    field && galaxy ? galaxy.options : undefined,
    galaxy?.properties ?? {},
    'sky',
    SIZE,
    field && { width, centre: [x - moved[0], y - moved[1]] },
  );
  const map = useMemo((): SkyMap | undefined => {
    const values = data?.maps[RENDERED[quantity]];
    if (!values) return undefined;
    const isLight = quantity === 'intensity';
    return {
      values: isLight ? values : whereBright(values, data.maps.light, FAINT),
      nx: data.size,
      ny: data.size,
      frame: frameAbout([x, y], data.step, [data.size, data.size]),
      colours: quantity === 'velocity' ? (data.vsys ?? 'median') : 'sequential',
      zero: isLight,
      unit: isLight ? '' : 'km/s',
    };
  }, [data, quantity, x, y]);
  return { map: useLast(map), isFailed: isError };
}
