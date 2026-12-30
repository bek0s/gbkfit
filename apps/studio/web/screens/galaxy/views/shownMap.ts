// The values of a map of a galaxy as a view draws them, and the range of their colours
import { LEAST_LIGHT, whereBright } from '@/entities/evaluation/light';
import { galaxyMapOf, type GalaxyPicture } from '@/entities/galaxy/queries';
import type { GalaxyQuantity } from '@/shared/api/contract';
import { extentOf } from '@/shared/lib/series';
import { velocityRange } from '@/shared/map/range';
import type { Scale } from '@/shared/map/scale';
import type { ViewQuantity } from './content';
import { lightOn } from './light';

// The quantity that a map shows. Face-on it can be the speed in the plane.
export type ShownQuantity = ViewQuantity | 'speed';

interface ShownMap {
  // The values to draw, with the light on its scale, and the range of the colours
  shown: Float32Array;
  range: [number, number];
  // The unscaled values, and those at the ends of the colour bar
  values: Float32Array;
  bar: [number, number];
  // Whether any pixel has a value
  any: boolean;
}

// The quantity of the server for each quantity shown. The speed has two, vx and vy. One of them is
// enough here, because both have the same components.
const QUANTITY_OF: Record<ShownQuantity, GalaxyQuantity> = {
  light: 'surface_brightness',
  velocity: 'velocity',
  dispersion: 'dispersion',
  speed: 'velocity_x',
};

// A map of all the components, or of one. The motions are shown only where there is light.
export function shownMapOf(
  galaxy: GalaxyPicture,
  quantity: ShownQuantity,
  component: string | null,
  scale: Scale,
): ShownMap {
  const raw =
    quantity === 'speed'
      ? speedOf(
          galaxyMapOf(galaxy, 'velocity_x', component),
          galaxyMapOf(galaxy, 'velocity_y', component),
        )
      : galaxyMapOf(galaxy, QUANTITY_OF[quantity], component);
  const light =
    quantity === 'light' ? undefined : lightOf(galaxy, component, QUANTITY_OF[quantity]);
  const values = raw
    ? whereBright(raw, light, LEAST_LIGHT.alone)
    : new Float32Array(galaxy.size ** 2).fill(NaN);
  const range = extentOf(values);
  if (range === null) return { shown: values, range: [0, 1], values, bar: [0, 1], any: false };
  if (quantity === 'light') {
    const { on, range: ofColours, bar } = lightOn(scale, range[1]);
    return { shown: values.map(on), range: ofColours, values, bar, any: true };
  }
  const bar = velocityRange(
    quantity === 'velocity' ? aboutSystemic(range, galaxy.systemic_velocity) : range,
  );
  return { shown: values, range: bar, values, bar, any: true };
}

// The range of velocities, made symmetric about the systemic velocity if this is known
function aboutSystemic([low, high]: [number, number], systemic: number | null): [number, number] {
  if (systemic === null) return [low, high];
  const half = Math.max(high - systemic, systemic - low);
  return [systemic - half, systemic + half];
}

const speedOf = (vx: Float32Array | undefined, vy: Float32Array | undefined) =>
  vx && vy && vx.map((x, i) => Math.hypot(x, vy[i]));

// The light that the server has weighed a quantity by: that of the component, or of all the
// components that have the quantity. Undefined if no component has it.
function lightOf(
  galaxy: GalaxyPicture,
  component: string | null,
  quantity: GalaxyQuantity,
): Float32Array | undefined {
  if (component !== null) return galaxyMapOf(galaxy, 'surface_brightness', component);
  const having = galaxy.maps.filter((map) => map.quantity === quantity && map.component !== null);
  if (having.length === 0) return undefined;
  const total = new Float32Array(galaxy.size ** 2);
  for (const map of having) {
    const light = galaxyMapOf(galaxy, 'surface_brightness', map.component);
    if (light) for (let i = 0; i < total.length; i++) total[i] += Math.abs(light[i]) || 0;
  }
  return total;
}
