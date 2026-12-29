// A map of a galaxy as it is built: its
// light, velocity or dispersion, of all its components or of one, as
// seen, face-on (its motions in its plane as arrows) or edge-on. The map
// is in a map panel (see MapPanel: as every map of the Studio), rendered at
// about its size on the screen, about the galaxy; its light on the scale
// of all the views (see light).
import { useDebouncedValue, useElementSize } from '@mantine/hooks';
import { useId, useMemo } from 'react';
import {
  mapOf,
  useGalaxyMaps,
  type GalaxyPicture,
  type GalaxyToDraw,
} from '@/entities/galaxy/queries';
import type { Options } from '@/entities/library/schema';
import { errorText } from '@/entities/parameter/errorText';
import type { GalaxyQuantity } from '@/shared/api/contract';
import { extentOf } from '@/shared/lib/series';
import { frameAbout } from '@/shared/lib/sky';
import { useLastAnswer } from '@/shared/lib/useLast';
import type { Scale } from '@/shared/map/scale';
import { Marks } from '@/shared/map/Marks';
import { useMapPixels } from '@/shared/map/pixels';
import { velocityRange } from '@/shared/map/range';
import { useMapLook } from '@/shared/map/useMapLook';
import type { KeptZoom } from '@/shared/map/useZoom';
import { Empty } from '@/shared/ui/state/Empty';
import { Failure } from '@/shared/ui/state/Note';
import { Waiting } from '@/shared/ui/state/Waiting';
import { useViews } from './context';
import { lightOn } from './light';
import styles from './Viewer.module.css';
import { ViewError } from './ViewError';
import { ViewMap } from './ViewMap';

export type Orientation = 'sky' | 'face-on' | 'edge-on';
export type Quantity = 'light' | 'velocity' | 'dispersion';

// The faintest light whose velocity and dispersion show, of the peak of
// the light (an exponential disk has light everywhere)
const FAINTEST = 0.005;

// The arrows of the motions in the plane: about this many across the
// window, each at most as long as the space between them
const ARROWS_ACROSS = 18;

// The widths of the line of an arrow and of its halo, and the size of its head (px)
const LINE = 1.3;
const HALO = 3.6;
const HEAD = 8;

// The marker of the head on a line of a width, which its size is given in
const headOn = (width: number) => ({
  viewBox: '0 0 6 6',
  refX: 5,
  refY: 3,
  markerWidth: HEAD / width,
  markerHeight: HEAD / width,
  orient: 'auto',
});

// The pixels across a render: about half those of the map on the screen,
// in steps (so that a small change of the window does not render again).
// A galaxy with depth (a thick disk, a cone, a spheroid) is rendered on a
// grid of voxels as deep as the field is wide, whose cost grows as the
// cube of its size: fewer pixels. While it changes (e.g. a slider is
// moved), fewer still; as it settles, sharp again.
function renderSize(shown: number, deep: boolean, moving: boolean): number {
  const full = Math.min(deep ? 256 : 384, Math.max(128, Math.round(shown / 2 / 32) * 32));
  return moving ? Math.min(full, deep ? 128 : 192) : full;
}

// Whether a galaxy has depth (see renderSize)
function hasDepth(galaxy: Options): boolean {
  const components = Array.isArray(galaxy.components) ? galaxy.components : [galaxy.components];
  return components.some((c) => {
    const component = c as Options | undefined;
    if (!component) return false;
    const type = String(component.type);
    return type.endsWith('thick_disk') || type.endsWith('cone') || type.endsWith('spheroid');
  });
}

// Whether a galaxy has height (a thick disk, a cone, a spheroid,
// particles): one of thin disks and points alone lies in a plane, and is
// a line seen edge-on
export function hasHeight(galaxy: Options): boolean {
  const components = Array.isArray(galaxy.components) ? galaxy.components : [galaxy.components];
  return components.some((c) => {
    const component = c as Options | undefined;
    const type = String(component?.type);
    return component !== undefined && !type.endsWith('thin_disk') && !type.endsWith('point');
  });
}

// (a change within this long of the last is one of a gesture: see
// renderSize)
const SETTLE_MS = 350;

interface RenderMapProps {
  galaxy: GalaxyToDraw;
  orientation: Orientation;
  quantity: Quantity;
  // The component shown alone, if any
  isolated: string | null;
  // The scale of its light
  scale: Scale;
  // The part of it shown, which the views share
  zoom: KeptZoom;
  // The length of an arcsec at the galaxy (kpc), if known
  kpcPerArcsec: number | null;
}

// A render of the galaxy: its map, in a map panel, as large as its place
export function RenderMap({
  galaxy,
  orientation,
  quantity,
  isolated,
  scale,
  zoom,
  kpcPerArcsec,
}: RenderMapProps) {
  const { ref: box, width, height } = useElementSize();
  const side = Math.max(120, Math.min(width, height - 40));
  const key = JSON.stringify([galaxy, orientation]);
  const [settledKey] = useDebouncedValue(key, SETTLE_MS);
  const size = renderSize(
    side || 400,
    useMemo(() => hasDepth(galaxy.content), [galaxy.content]),
    settledKey !== key,
  );
  const {
    data: shown,
    error,
    isStale,
  } = useLastAnswer(useGalaxyMaps({ ...galaxy, view: orientation, size }));
  const { params } = useViews();
  const why = error && errorText(error, params);
  const n = shown?.size ?? size;
  // (face-on, the velocity on the line of sight is none: the speed in the
  // plane, under its arrows)
  const arrows = orientation === 'face-on' && quantity === 'velocity';
  const what: Shown = arrows ? 'speed' : quantity;
  const map = useMemo(
    () => (shown ? shownOf(shown, what, isolated, scale) : null),
    [shown, what, isolated, scale],
  );
  const unit = quantity === 'light' ? '' : 'km/s';
  const frame = useMemo(
    () => (shown ? frameAbout(shown.centre, shown.pixel_scale, [n, n]) : null),
    [shown, n],
  );
  const look = useMapLook([n, n], frame, undefined, zoom);
  return (
    <ViewMap
      ref={box}
      isStale={isStale && shown !== undefined}
      look={look}
      map={map && { values: map.shown, read: map.values, unit }}
      colours={{
        range: map?.range ?? [0, 1],
        diverging: what === 'velocity',
        bar: map ? { range: map.bar, scale: quantity === 'light' ? scale : 'linear' } : undefined,
        stretchKey: `galaxy/${quantity}`,
      }}
      kpcPerArcsec={kpcPerArcsec}
      isRender
      label={`The ${quantity} of the galaxy`}
      fallback={
        why ? (
          <Empty>
            <Failure>{why}</Failure>
          </Empty>
        ) : (
          <Waiting />
        )
      }
    >
      {arrows && shown && <Arrows galaxy={shown} component={isolated} />}
      {map && !map.any && (
        <p
          className={styles.note}
          title={quantity === 'light' ? undefined : 'It needs motions, and light to weigh them'}
        >
          No {quantity} here
        </p>
      )}
      {why && shown && <ViewError message={why} />}
    </ViewMap>
  );
}

// What a map shows: a quantity, or (face-on) the speed in the plane
type Shown = Quantity | 'speed';

function speedOf(
  vx: Float32Array | undefined,
  vy: Float32Array | undefined,
): Float32Array | undefined {
  if (!vx || !vy) return undefined;
  return vx.map((x, i) => Math.hypot(x, vy[i]));
}

// The light of the components of a galaxy that have a map of a quantity (of
// one, if given), summed
function lightOf(
  galaxy: GalaxyPicture,
  component: string | null,
  quantity: GalaxyQuantity,
): Float32Array | undefined {
  if (component !== null) return mapOf(galaxy, 'surface_brightness', component);
  const having = galaxy.maps.filter((map) => map.quantity === quantity && map.component !== null);
  if (having.length === 0) return undefined;
  const total = new Float32Array(galaxy.size * galaxy.size);
  for (const map of having) {
    const light = mapOf(galaxy, 'surface_brightness', map.component);
    if (light) for (let i = 0; i < total.length; i++) total[i] += Math.abs(light[i]) || 0;
  }
  return total;
}

interface ShownMap {
  // The values (of the light, on its scale) and their range for colours
  shown: Float32Array;
  range: [number, number];
  // The values as they are, and their range for the colour bar
  values: Float32Array;
  bar: [number, number];
  any: boolean;
}

// The quantity of a map of the server that each shows (of the speed: its
// parts along x and y are weighed as one)
const QUANTITY_OF: Record<Shown, GalaxyQuantity> = {
  light: 'surface_brightness',
  velocity: 'velocity',
  dispersion: 'dispersion',
  speed: 'velocity_x',
};

// The map of a quantity of a galaxy (of all its components or of one), its
// velocity and dispersion where there is light (above FAINTEST of its
// peak), its light on a scale
function shownOf(
  galaxy: GalaxyPicture,
  quantity: Shown,
  component: string | null,
  scale: Scale,
): ShownMap {
  const n = galaxy.size * galaxy.size;
  // (the speed in the plane of the sky, of its parts along x and y)
  const raw =
    quantity === 'speed'
      ? speedOf(mapOf(galaxy, 'velocity_x', component), mapOf(galaxy, 'velocity_y', component))
      : mapOf(galaxy, QUANTITY_OF[quantity], component);
  if (!raw) {
    const empty = new Float32Array(n).fill(NaN);
    return { shown: empty, range: [0, 1], values: empty, bar: [0, 1], any: false };
  }
  // (the light that weighs a velocity or a dispersion: of the components
  // that have it, as the server weighs them)
  const light =
    quantity === 'light' ? undefined : lightOf(galaxy, component, QUANTITY_OF[quantity]);
  const faintest = light ? FAINTEST * (extentOf(light)?.[1] ?? 0) : 0;
  const values = light ? raw.map((v, i) => (light[i] > faintest ? v : NaN)) : raw;
  const range = extentOf(values);
  if (range === null) return { shown: values, range: [0, 1], values, bar: [0, 1], any: false };
  if (quantity === 'velocity') {
    // (diverging about the systemic velocity)
    const middle = galaxy.systemic_velocity ?? (range[0] + range[1]) / 2;
    const half = Math.max(range[1] - middle, middle - range[0]);
    const bar = velocityRange([middle - half, middle + half]);
    return { shown: values, range: bar, values, bar, any: true };
  }
  if (quantity === 'dispersion' || quantity === 'speed') {
    const bar = velocityRange(range);
    return { shown: values, range: bar, values, bar, any: true };
  }
  const drawn = lightOn(scale, range[1]);
  return { shown: values.map(drawn.on), range: drawn.range, values, bar: drawn.bar, any: true };
}

// The motions in the plane of the sky (vx, vy) as arrows over the map,
// where there is light; in the pixels of the window
function Arrows({ galaxy, component }: { galaxy: GalaxyPicture; component: string | null }) {
  const [x0, x1, y0, y1] = useMapPixels().shown;
  // (the ids of its markers, its own: another view may show arrows too,
  // and a marker of a hidden one draws none)
  const marker = useId();
  const vx = mapOf(galaxy, 'velocity_x', component);
  const vy = mapOf(galaxy, 'velocity_y', component);
  const light = mapOf(galaxy, 'surface_brightness', component);
  const arrows = useMemo(() => {
    if (!vx || !vy || !light) return [];
    const n = galaxy.size;
    const every = Math.max(2, (x1 - x0 + 1) / ARROWS_ACROSS);
    const faintest = FAINTEST * 4 * (extentOf(light)?.[1] ?? 0);
    let fastest = 0;
    for (let i = 0; i < n * n; i++) {
      const speed = Math.hypot(vx[i], vy[i]);
      if (Number.isFinite(speed) && light[i] > faintest) fastest = Math.max(fastest, speed);
    }
    if (fastest === 0) return [];
    const length = (every * 0.9) / fastest;
    const result: { x: number; y: number; dx: number; dy: number; key: number }[] = [];
    for (let y = y0 + every / 2; y <= y1; y += every) {
      for (let x = x0 + every / 2; x <= x1; x += every) {
        // (what is shown can reach beyond the map: see useZoom)
        if (x < 0 || y < 0 || x >= n || y >= n) continue;
        const i = Math.floor(y) * n + Math.floor(x);
        if (!Number.isFinite(vx[i]) || !Number.isFinite(vy[i]) || !(light[i] > faintest)) continue;
        result.push({
          x: x + 0.5,
          y: n - y - 0.5,
          dx: vx[i] * length,
          dy: -vy[i] * length,
          key: i,
        });
      }
    }
    return result;
  }, [vx, vy, light, galaxy.size, x0, x1, y0, y1]);
  return (
    <Marks>
      <defs>
        <marker id={`${marker}-arrow`} {...headOn(LINE)}>
          <path className={styles.head} d="M0,0 L6,3 L0,6 z" />
        </marker>
        <marker id={`${marker}-halo`} {...headOn(HALO)} overflow="visible">
          <path className={styles.haloHead} d="M0,0 L6,3 L0,6 z" />
        </marker>
      </defs>
      {/* Each over a halo, to read on light and dark alike */}
      <g className={styles.halo} strokeWidth={HALO}>
        {arrows.map((a) => (
          <line
            key={a.key}
            x1={a.x - a.dx / 2}
            y1={a.y - a.dy / 2}
            x2={a.x + a.dx / 2}
            y2={a.y + a.dy / 2}
            markerEnd={`url(#${marker}-halo)`}
          />
        ))}
      </g>
      <g className={styles.arrows} strokeWidth={LINE}>
        {arrows.map((a) => (
          <line
            key={a.key}
            x1={a.x - a.dx / 2}
            y1={a.y - a.dy / 2}
            x2={a.x + a.dx / 2}
            y2={a.y + a.dy / 2}
            markerEnd={`url(#${marker}-arrow)`}
          />
        ))}
      </g>
    </Marks>
  );
}
