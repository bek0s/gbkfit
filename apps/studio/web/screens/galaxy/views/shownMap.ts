// The values of a map of a galaxy as a view of it draws them, and what their colours span.
import { LEAST_LIGHT, whereBright } from '@/entities/evaluation/light';
import { galaxyMapOf, type GalaxyPicture } from '@/entities/galaxy/queries';
import type { GalaxyQuantity } from '@/shared/api/contract';
import { extentOf } from '@/shared/lib/series';
import { velocityRange } from '@/shared/map/range';
import type { Scale } from '@/shared/map/scale';
import type { ViewQuantity } from './content';
import { lightOn } from './light';

// What a map shows: a quantity, or, face-on, the speed in the plane
export type ShownQuantity = ViewQuantity | 'speed';

interface ShownMap {
  // The light on its scale, anything else as it is, and the range of its colours
  shown: Float32Array;
  range: [number, number];
  // The values as they are, and those at the ends of the colour bar
  values: Float32Array;
  bar: [number, number];
  // Whether any is known
  any: boolean;
}

// The quantity of the server of each: of the speed, one of its two parts, which have the same
// components
const QUANTITY_OF: Record<ShownQuantity, GalaxyQuantity> = {
  light: 'surface_brightness',
  velocity: 'velocity',
  dispersion: 'dispersion',
  speed: 'velocity_x',
};

// The map of a quantity of all the components of a galaxy, or of one: its motions where there
// is light, its light on a scale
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

// The range of velocities as far on either side of the systemic velocity, or, without one, as
// it is
function aboutSystemic([low, high]: [number, number], systemic: number | null): [number, number] {
  if (systemic === null) return [low, high];
  const half = Math.max(high - systemic, systemic - low);
  return [systemic - half, systemic + half];
}

const speedOf = (vx: Float32Array | undefined, vy: Float32Array | undefined) =>
  vx && vy && vx.map((x, i) => Math.hypot(x, vy[i]));

// The light that the server weighs a quantity by: of the component, or of all those that have
// the quantity (undefined: none has it)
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
