// A map of the galaxy itself: the light, the velocity or the dispersion, on the sky, face-on or
// edge-on. It shows all the components, or one alone. Face-on, arrows show the motions in the
// plane.
import { useElementSize } from '@mantine/hooks';
import { useId, useMemo } from 'react';
import { LEAST_LIGHT } from '@/entities/evaluation/light';
import {
  galaxyMapOf,
  useGalaxyMaps,
  type GalaxyPicture,
  type GalaxyToDraw,
} from '@/entities/galaxy/queries';
import { errorText } from '@/entities/parameter/errorText';
import { extentOf } from '@/shared/lib/series';
import { frameAbout } from '@/shared/lib/sky';
import { useLastAnswer } from '@/shared/lib/useLast';
import type { Scale } from '@/shared/map/scale';
import { Marks } from '@/shared/map/Marks';
import { useMapPixels } from '@/shared/map/pixels';
import { useMapLook } from '@/shared/map/useMapLook';
import type { KeptZoom } from '@/shared/map/useZoom';
import { useSettled } from '@/shared/ui/hooks/useSettled';
import { Empty } from '@/shared/ui/state/Empty';
import { Failure } from '@/shared/ui/state/Note';
import { Waiting } from '@/shared/ui/state/Waiting';
import type { Orientation, ViewQuantity } from './content';
import { useGalaxyViews } from './context';
import { shownMapOf, type ShownQuantity } from './shownMap';
import styles from './Viewer.module.css';
import { ViewError } from './ViewError';
import { ViewMap } from './ViewMap';
import { ViewNote } from './ViewNote';

// About this many arrows fit across the window. An arrow is at most as long as the space between
// two of them.
const ARROWS_ACROSS = 18;

// The widths of an arrow and of its halo, and the size of its head, in px
const LINE = 1.3;
const HALO = 3.6;
const HEAD = 8;

// The marker for the head of an arrow. SVG measures a marker in widths of its line.
const headOn = (width: number) => ({
  viewBox: '0 0 6 6',
  refX: 5,
  refY: 3,
  markerWidth: HEAD / width,
  markerHeight: HEAD / width,
  orient: 'auto',
});

// The number of pixels across a render: about half of those that the map has on the screen, in
// steps, so a small change of the window needs no new render. A galaxy with depth, e.g. a thick
// disk, is rendered in voxels, and the cost grows as the cube of the size, so it has fewer pixels.
// While the galaxy changes, e.g. under a slider, renders are smaller still.
function renderSize(shown: number, deep: boolean, moving: boolean): number {
  const full = Math.min(deep ? 256 : 384, Math.max(128, Math.round(shown / 2 / 32) * 32));
  return moving ? Math.min(full, deep ? 128 : 192) : full;
}

// The galaxy counts as changing for this long after its last change
const SETTLE_MS = 350;

interface RenderMapProps {
  galaxy: GalaxyToDraw;
  orientation: Orientation;
  quantity: ViewQuantity;
  // The name of the component shown alone; null for all of them
  isolated: string | null;
  scale: Scale;
  // The zoom, which the views share
  zoom: KeptZoom;
  // The length of an arcsec at the galaxy, in kpc; null if not known
  kpcPerArcsec: number | null;
}

// A map of the galaxy, rendered at a size that fits its place on the screen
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
  const settledKey = useSettled(key, SETTLE_MS);
  const { params, hasDepth } = useGalaxyViews();
  const size = renderSize(side || 400, hasDepth, settledKey !== key);
  const {
    data: shown,
    error,
    isStale,
  } = useLastAnswer(useGalaxyMaps({ ...galaxy, view: orientation, size }));
  const why = error && errorText(error, params);
  const n = shown?.size ?? size;
  // Face-on there is no velocity on the line of sight. The map shows the speed in the plane
  // instead, under arrows.
  const arrows = orientation === 'face-on' && quantity === 'velocity';
  const what: ShownQuantity = arrows ? 'speed' : quantity;
  const map = useMemo(
    () => (shown ? shownMapOf(shown, what, isolated, scale) : null),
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
        <ViewNote
          title={quantity === 'light' ? undefined : 'It needs motions, and light to weigh them'}
        >
          No {quantity} here
        </ViewNote>
      )}
      {why && shown && <ViewError message={why} />}
    </ViewMap>
  );
}

// Arrows over the map for the motions in its plane, where there is light
function Arrows({ galaxy, component }: { galaxy: GalaxyPicture; component: string | null }) {
  const [x0, x1, y0, y1] = useMapPixels().shown;
  // The markers need ids of their own. Another view can have arrows too, and a marker in a hidden
  // view draws nothing.
  const marker = useId();
  const vx = galaxyMapOf(galaxy, 'velocity_x', component);
  const vy = galaxyMapOf(galaxy, 'velocity_y', component);
  const light = galaxyMapOf(galaxy, 'surface_brightness', component);
  const arrows = useMemo(() => {
    if (!vx || !vy || !light) return [];
    const n = galaxy.size;
    const every = Math.max(2, (x1 - x0 + 1) / ARROWS_ACROSS);
    const faintest = 4 * LEAST_LIGHT.alone * (extentOf(light)?.[1] ?? 0);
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
        // The window can reach beyond the map (see useZoom)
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
      {/* Each arrow has a halo, so it is readable on light and on dark colours */}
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
