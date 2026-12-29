// A map of a galaxy as it is built (see the server's /views/galaxy): its
// light, velocity or dispersion, of all its components or of one, as
// seen, face-on (its motions in its plane as arrows) or edge-on. The map
// is in a map panel (see MapPanel: as every map of the Studio), rendered at
// about its size on the screen, about the galaxy; its light on the scale
// of all the views (see light).
import { useDebouncedValue, useElementSize } from '@mantine/hooks';
import { useId, useMemo, useRef } from 'react';
import type { Options } from '@/entities/library/schema';
import { useGalaxyRender, type GalaxyRender } from '@/shared/api/queries';
import { frameAbout } from '@/shared/lib/sky';
import type { Scale } from '@/shared/map/scale';
import { MapPanel, SelectTools, useMapLook } from '@/shared/map/MapPanel';
import { velocityRange } from '@/shared/map/range';
import type { KeptZoom, Region } from '@/shared/map/useZoom';
import { lightOn } from './light';
import { PaneTools } from './paneTools';
import { ViewError } from './ViewError';

export type Orientation = 'sky' | 'face-on' | 'edge-on';
export type Quantity = 'light' | 'velocity' | 'dispersion';

// The faintest light whose velocity and dispersion show, of the peak of
// the light (an exponential disk has light everywhere)
const FAINTEST = 0.005;

// The arrows of the motions in the plane: about this many across the
// window, each at most as long as the space between them
const ARROWS_ACROSS = 18;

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
  project: string;
  // The options and the properties (for the render; see params.forRender)
  // of the galaxy, as they settle
  galaxy: Options;
  properties: Record<string, unknown>;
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
  project,
  galaxy,
  properties,
  orientation,
  quantity,
  isolated,
  scale,
  zoom,
  kpcPerArcsec,
}: RenderMapProps) {
  const { ref: box, width, height } = useElementSize();
  const side = Math.max(120, Math.min(width, height - 40));
  const key = JSON.stringify([galaxy, properties, orientation]);
  const [settledKey] = useDebouncedValue(key, SETTLE_MS);
  const size = renderSize(
    side || 400,
    useMemo(() => hasDepth(galaxy), [galaxy]),
    settledKey !== key,
  );
  const render = useGalaxyRender(project, galaxy, properties, orientation, size);
  // (the last render that worked stays while the galaxy has a problem)
  const last = useRef<GalaxyRender | undefined>(undefined);
  if (render.data) last.current = render.data;
  const shown = render.data ?? last.current;
  const n = shown?.size ?? size;
  // (face-on, the velocity on the line of sight is none: the speed in the
  // plane, under its arrows)
  const arrows = orientation === 'face-on' && quantity === 'velocity';
  const what: Shown = arrows ? 'speed' : quantity;
  const map = useMemo(
    () => (shown ? mapOf(shown, what, isolated, scale) : null),
    [shown, what, isolated, scale],
  );
  const unit = quantity === 'light' ? '' : 'km/s';
  const frame = useMemo(
    () => (shown ? frameAbout(shown.centre, shown.step, [n, n]) : null),
    [shown, n],
  );
  const look = useMapLook([n, n], frame, undefined, zoom);
  return (
    <div
      className="gx-render"
      ref={box}
      data-stale={(render.isError && shown !== undefined) || undefined}
    >
      <MapPanel
        look={look}
        values={map?.shown ?? null}
        read={map?.values}
        range={map?.range ?? [0, 1]}
        bar={map?.bar}
        scale={quantity === 'light' ? scale : 'linear'}
        diverging={what === 'velocity'}
        unit={unit}
        stretchKey={`galaxy/${quantity}`}
        pixels={false}
        smooth
        label={`The ${quantity} of the galaxy`}
        kpcPerArcsec={kpcPerArcsec}
        note={
          render.error ? (
            <ViewError message={render.error.message} />
          ) : (
            <div className="gx-map-wait" />
          )
        }
        over={(_, window) => (
          <>
            {arrows && shown && <Arrows render={shown} component={isolated} window={window} />}
            {map && !map.any && (
              <p
                className="gx-map-note"
                title={
                  quantity === 'light' ? undefined : 'It needs motions, and light to weigh them'
                }
              >
                No {quantity} here
              </p>
            )}
            {render.error && shown && <ViewError message={render.error.message} over />}
          </>
        )}
      />
      <PaneTools>
        <SelectTools look={look} />
      </PaneTools>
    </div>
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

// The light of the components of a render that have a map (of one, if
// given), summed
function lightOf(
  render: GalaxyRender,
  component: string | null,
  map: string,
): Float32Array | undefined {
  if (component !== null) return render.maps[`${component}/light`];
  const names = Object.keys(render.maps)
    .filter((key) => key.endsWith(`/${map}`))
    .map((key) => key.slice(0, -map.length - 1));
  if (names.length === 0) return undefined;
  const total = new Float32Array(render.size * render.size);
  for (const name of names) {
    const light = render.maps[`${name}/light`];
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

// The map of a quantity of a render (of all its components or of one), its
// velocity and dispersion where there is light (above FAINTEST of its
// peak), its light on a scale
function mapOf(
  render: GalaxyRender,
  quantity: Shown,
  component: string | null,
  scale: Scale,
): ShownMap {
  const prefix = component === null ? '' : `${component}/`;
  const n = render.size * render.size;
  // (the speed in the plane of the sky, of its parts along x and y)
  const raw =
    quantity === 'speed'
      ? speedOf(render.maps[`${prefix}vx`], render.maps[`${prefix}vy`])
      : render.maps[`${prefix}${quantity}`];
  // (the light that weighs a velocity or a dispersion: of the components
  // that have it, as the server weighs them)
  const light =
    quantity === 'light'
      ? render.maps[`${prefix}light`]
      : lightOf(render, component, quantity === 'speed' ? 'vx' : quantity);
  if (!raw) {
    const empty = new Float32Array(n).fill(NaN);
    return { shown: empty, range: [0, 1], values: empty, bar: [0, 1], any: false };
  }
  let values = raw;
  if (quantity !== 'light' && light) {
    const peak = finiteRange(light)?.[1] ?? 0;
    values = raw.map((v, i) => (light[i] > FAINTEST * peak ? v : NaN));
  }
  const range = finiteRange(values);
  if (range === null) return { shown: values, range: [0, 1], values, bar: [0, 1], any: false };
  if (quantity === 'velocity') {
    // (diverging about the systemic velocity)
    const middle = render.vsys ?? (range[0] + range[1]) / 2;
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

function finiteRange(values: Float32Array): [number, number] | null {
  let low = Infinity;
  let high = -Infinity;
  for (const v of values) {
    if (Number.isFinite(v)) {
      if (v < low) low = v;
      if (v > high) high = v;
    }
  }
  return low <= high ? [low, high] : null;
}

// The motions in the plane of the sky (vx, vy) as arrows over the map,
// where there is light; in the pixels of the window
function Arrows({
  render,
  component,
  window,
}: {
  render: GalaxyRender;
  component: string | null;
  window: Region;
}) {
  // (the ids of its markers, its own: another view may show arrows too,
  // and a marker of a hidden one draws none)
  const marker = useId();
  const prefix = component === null ? '' : `${component}/`;
  const vx = render.maps[`${prefix}vx`];
  const vy = render.maps[`${prefix}vy`];
  const light = render.maps[`${prefix}light`];
  const arrows = useMemo(() => {
    if (!vx || !vy || !light) return [];
    const n = render.size;
    const [x0, x1, y0, y1] = window;
    const every = Math.max(2, (x1 - x0 + 1) / ARROWS_ACROSS);
    const faintest = FAINTEST * 4 * (finiteRange(light)?.[1] ?? 0);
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
        // (the window can reach beyond the map: see useZoom)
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
  }, [vx, vy, light, render.size, window]);
  const n = render.size;
  const [x0, x1, y0, y1] = window;
  const w = x1 - x0 + 1;
  return (
    <svg
      className="gx-arrows"
      viewBox={`${x0} ${n - 1 - y1} ${w} ${y1 - y0 + 1}`}
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      <defs>
        <marker
          id={`${marker}-arrow`}
          viewBox="0 0 6 6"
          refX="5"
          refY="3"
          markerWidth="4"
          markerHeight="4"
          orient="auto"
        >
          <path d="M0,0 L6,3 L0,6 z" />
        </marker>
        <marker
          id={`${marker}-halo`}
          viewBox="-1 -1 8 8"
          refX="5"
          refY="3"
          markerWidth="3"
          markerHeight="3"
          orient="auto"
        >
          <path d="M0,0 L6,3 L0,6 z" />
        </marker>
      </defs>
      {/* (each over a dark halo, to read on light and dark alike) */}
      <g className="gx-arrow-halo">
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
    </svg>
  );
}
