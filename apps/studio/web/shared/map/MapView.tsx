// A map of values (ny by nx; the row y = 0 at the bottom, as on the sky)
// on a canvas, coloured over a range: sequentially, or diverging about
// the middle of the range (see ramp.ts). A pixel without a value (NaN),
// out of the range of the values kept, or left out (e.g. by the edits of
// moment maps), has the colour of the panel. It
// shows a window of its pixels (all of them by default), which the wheel
// asks to zoom about a pixel, and a double click to show whole. Its
// gestures: a click gives the pixel (x, y), which a mark can show; a drag
// pans the window, or, as a viewer asks (see MapPanel: its select tool),
// draws a region (x0, x1, y0, y1, inclusive), shown with the pixels out of
// it dimmed; a drag with the middle button, or with Space held, pans. The pixel under the
// pointer is given as it moves (none as it leaves, or drags).
// Another region (e.g. a crop) can be outlined, what is out of it dimmed,
// and changed by a handle at each of its corners, and a contour drawn. A
// press or a drag with the right button stretches its colours as QFitsView
// does (see stretchAt), by where the pointer is on the map: across, the
// value at the middle of the ramp (to the right, higher), and up and down,
// how much of the range the ramp spans about it (at the top, twice the
// range; at the bottom, none of it: two colours). At the centre of the
// map they are as they were.
import { useEffect, useRef, useState, type PointerEvent } from 'react';
import { packed, rgb, useRamp } from '@/shared/design/ramp';
import { useTokens } from '@/shared/design/tokens';
import { handleProps } from '@/shared/ui/hooks/drag';
import { useWheel } from '@/shared/ui/hooks/useWheel';
import { paintRaster } from './paint';
import { stretchAt, UNSTRETCHED, type Stretch } from './stretch';
import type { Region } from './useZoom';

// Whether Space is held (a drag then pans, as in image editors), not as it
// is typed in a field; the root of the page is marked with it, for the
// cursor (followed once, for every map)
const space = { held: false, followed: false };

function followSpace() {
  if (space.followed) return;
  space.followed = true;
  const typing = (target: EventTarget | null) =>
    target instanceof HTMLElement &&
    (target.isContentEditable ||
      ['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON'].includes(target.tagName));
  const set = (held: boolean) => {
    space.held = held;
    if (held) document.documentElement.dataset.space = '';
    else delete document.documentElement.dataset.space;
  };
  window.addEventListener(
    'keydown',
    (event) => event.code === 'Space' && !typing(event.target) && set(true),
  );
  window.addEventListener('keyup', (event) => event.code === 'Space' && set(false));
  window.addEventListener('blur', () => set(false));
}

// How far the pointer moves (in screen pixels) before a click is a drag
const DRAG = 4;

export function MapView({
  values,
  shape,
  range,
  diverging = false,
  kept = null,
  out = null,
  window = null,
  mark,
  region = null,
  outline = null,
  onOutline,
  contour = null,
  stretch = UNSTRETCHED,
  onStretch,
  onPick,
  onRegion,
  onZoom,
  onPan,
  onWhole,
  onHover,
  label,
}: {
  values: Float32Array;
  shape: number[];
  range: [number, number];
  diverging?: boolean;
  // The range of the values kept (null: all; an end null: open)
  kept?: [number | null, number | null] | null;
  // The pixels left out (1; null: none), as the values
  out?: Uint8Array | null;
  // The pixels shown (null: all), and how the wheel zooms about a pixel
  // (by a factor: above 1 in, below 1 out)
  window?: Region | null;
  mark?: [number, number];
  region?: Region | null;
  // (another region, and what a drag of one of its corners gives; none: it
  // cannot be changed)
  outline?: Region | null;
  onOutline?: (region: Region) => void;
  // (a path in its pixels, as of contourPath)
  contour?: string | null;
  // (what a press or a drag with the right button gives)
  stretch?: Stretch;
  onStretch?: (stretch: Stretch) => void;
  onPick?: (x: number, y: number) => void;
  onRegion?: (region: Region) => void;
  onZoom?: (x: number, y: number, factor: number) => void;
  // How a drag pans the window (by whole pixels), and how a double click
  // shows it whole
  onPan?: (dx: number, dy: number) => void;
  onWhole?: () => void;
  onHover?: (pixel: [number, number] | null) => void;
  label: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [ny, nx] = shape;
  const [wx0, wx1, wy0, wy1] = window ?? [0, nx - 1, 0, ny - 1];
  const [w, h] = [wx1 - wx0 + 1, wy1 - wy0 + 1];
  // Where a press started (its pixel and its point on the screen, and
  // whether it pans), and the region dragged from it so far
  const press = useRef<{ pixel: [number, number]; at: [number, number]; pans: boolean } | null>(
    null,
  );
  useEffect(followSpace, []);
  const [dragged, setDragged] = useState<Region | null>(null);
  // (the pan not yet made whole pixels, and where the pointer was)
  const panned = useRef<{ at: [number, number]; rest: [number, number] } | null>(null);
  // (whether the right button is down, stretching the colours)
  const stretching = useRef(false);
  const [keepLow, keepHigh] = kept ?? [null, null];
  const ramp = useRamp(diverging);
  const { panel2 } = useTokens();
  useEffect(() => {
    const isAll = out === null && keepLow === null && keepHigh === null;
    paintRaster(
      canvas.current!,
      { values, nx, ny },
      {
        ramp,
        range,
        stretch,
        ground: packed(rgb(panel2)),
        window: [wx0, wx1, wy0, wy1],
        isShown: isAll
          ? undefined
          : (value, i) =>
              !out?.[i] &&
              (keepLow === null || value >= keepLow) &&
              (keepHigh === null || value <= keepHigh),
      },
    );
  }, [values, nx, ny, ramp, panel2, range, stretch, keepLow, keepHigh, out, wx0, wx1, wy0, wy1]);
  // The pixel under a point of the screen (within the map and the window,
  // or else, if asked, as it is: maybe beyond the map)
  const pixelAt = (clientX: number, clientY: number, within = true): [number, number] => {
    const box = canvas.current!.getBoundingClientRect();
    const x = wx0 + Math.floor(((clientX - box.left) / box.width) * w);
    const y = wy1 - Math.floor(((clientY - box.top) / box.height) * h);
    if (!within) return [x, y];
    return [
      Math.min(Math.min(wx1, nx - 1), Math.max(Math.max(wx0, 0), x)),
      Math.min(Math.min(wy1, ny - 1), Math.max(Math.max(wy0, 0), y)),
    ];
  };
  // (the pixel of the map under the pointer; none beyond the map)
  const onMap = (clientX: number, clientY: number): [number, number] | null => {
    const [x, y] = pixelAt(clientX, clientY, false);
    return x >= 0 && x < nx && y >= 0 && y < ny ? [x, y] : null;
  };
  useWheel(
    canvas,
    onZoom &&
      ((event) =>
        onZoom(...pixelAt(event.clientX, event.clientY, false), event.deltaY < 0 ? 1.25 : 0.8)),
  );
  // (the stretch of the point of the map under the pointer)
  const stretchTo = (event: { clientX: number; clientY: number }) => {
    const box = canvas.current!.getBoundingClientRect();
    const next = stretchAt(
      (event.clientX - box.left) / box.width,
      (event.clientY - box.top) / box.height,
    );
    if (next !== null) onStretch?.(next);
  };
  const between = ([ax, ay]: [number, number], [bx, by]: [number, number]): Region => [
    Math.min(ax, bx),
    Math.max(ax, bx),
    Math.min(ay, by),
    Math.max(ay, by),
  ];
  const shown = dragged ?? region;
  const lit = shown ?? outline;
  return (
    <div className="map" data-drag={onRegion ? 'region' : 'pan'}>
      <canvas
        ref={canvas}
        aria-label={label}
        onContextMenu={(event) => onStretch && event.preventDefault()}
        onPointerDown={(event) => {
          if (event.button === 2 && onStretch) {
            event.currentTarget.setPointerCapture(event.pointerId);
            stretching.current = true;
            onHover?.(null);
            stretchTo(event);
            return;
          }
          if (event.button !== 0 && event.button !== 1) return;
          // (the middle button pans, not scrolls)
          if (event.button === 1) event.preventDefault();
          event.currentTarget.setPointerCapture(event.pointerId);
          const pans = event.button === 1 || space.held || onRegion === undefined;
          press.current = {
            pixel: pixelAt(event.clientX, event.clientY),
            at: [event.clientX, event.clientY],
            pans,
          };
          panned.current = null;
        }}
        onPointerMove={(event) => {
          if (stretching.current) {
            stretchTo(event);
            return;
          }
          const start = press.current;
          if (start === null) {
            onHover?.(onMap(event.clientX, event.clientY));
            return;
          }
          const moved = Math.hypot(event.clientX - start.at[0], event.clientY - start.at[1]);
          // (a press that becomes a drag hides the pixel under the pointer;
          // a click keeps it, the pixel it picks)
          if (moved > DRAG) onHover?.(null);
          if (start.pans) {
            if (onPan === undefined || (panned.current === null && moved <= DRAG)) return;
            // (the pixels moved since the last move: the map follows the
            // pointer, so the window moves the other way)
            const box = event.currentTarget.getBoundingClientRect();
            const last = panned.current ?? { at: start.at, rest: [0, 0] };
            const dx = last.rest[0] - ((event.clientX - last.at[0]) / box.width) * w;
            const dy = last.rest[1] + ((event.clientY - last.at[1]) / box.height) * h;
            const [mx, my] = [Math.trunc(dx), Math.trunc(dy)];
            panned.current = { at: [event.clientX, event.clientY], rest: [dx - mx, dy - my] };
            if (mx !== 0 || my !== 0) onPan(mx, my);
            return;
          }
          if (onRegion === undefined) return;
          if (dragged !== null || moved > DRAG)
            setDragged(between(start.pixel, pixelAt(event.clientX, event.clientY)));
        }}
        onPointerUp={(event) => {
          if (stretching.current) {
            stretching.current = false;
            return;
          }
          const start = press.current;
          press.current = null;
          if (start === null) return;
          if (panned.current !== null) {
            panned.current = null;
            return;
          }
          // (the region to where the pointer is let go: the last drawn may
          // lag behind it)
          const now = pixelAt(event.clientX, event.clientY);
          if (dragged !== null) onRegion?.(between(start.pixel, now));
          else if (event.button === 0) onPick?.(...now);
          setDragged(null);
        }}
        onPointerCancel={() => {
          stretching.current = false;
          press.current = null;
          setDragged(null);
        }}
        onPointerLeave={() => press.current === null && onHover?.(null)}
        onDoubleClick={() => onWhole?.()}
        onAuxClick={(event) => event.button === 1 && event.preventDefault()}
      />
      {/* (in the pixels of the whole map; the window is its view) */}
      <svg
        viewBox={`${wx0} ${ny - 1 - wy1} ${w} ${h}`}
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        {/* (the pixels out of the region, or of the other one, dimmed: the
            map less the region) */}
        {lit && (
          <path
            className="map-out"
            fillRule="evenodd"
            d={`M0 0H${nx}V${ny}H0Z M${lit[0]} ${ny - 1 - lit[3]}H${lit[1] + 1}V${ny - lit[2]}H${lit[0]}Z`}
          />
        )}
        {shown && (
          <>
            {/* (light over a dark halo, to read on any map, in either scheme) */}
            <rect
              className="map-region-halo"
              x={shown[0]}
              y={ny - 1 - shown[3]}
              width={shown[1] - shown[0] + 1}
              height={shown[3] - shown[2] + 1}
            />
            <rect
              className="map-region"
              x={shown[0]}
              y={ny - 1 - shown[3]}
              width={shown[1] - shown[0] + 1}
              height={shown[3] - shown[2] + 1}
            />
          </>
        )}
        {outline && (
          <rect
            className="map-outline"
            x={outline[0]}
            y={ny - 1 - outline[3]}
            width={outline[1] - outline[0] + 1}
            height={outline[3] - outline[2] + 1}
          />
        )}
        {contour && <path className="map-contour" d={contour} />}
        {mark && (
          <rect className="map-mark" x={mark[0]} y={ny - 1 - mark[1]} width={1} height={1} />
        )}
      </svg>
      {outline && onOutline && (
        <Corners
          region={outline}
          window={[wx0, wx1, wy0, wy1]}
          shape={[ny, nx]}
          onChange={onOutline}
        />
      )}
    </div>
  );
}

// The handles of a region of a map, one at each of its corners (but those
// out of the window shown), each dragged by whole pixels, within the map
// and no further than the corner across
function Corners({
  region,
  window: [wx0, wx1, wy0, wy1],
  shape: [ny, nx],
  onChange,
}: {
  region: Region;
  window: Region;
  shape: [number, number];
  onChange: (region: Region) => void;
}) {
  const [x0, x1, y0, y1] = region;
  const [w, h] = [wx1 - wx0 + 1, wy1 - wy0 + 1];
  const moveTo = (left: boolean, bottom: boolean, event: PointerEvent<HTMLSpanElement>) => {
    const box = event.currentTarget.parentElement!.getBoundingClientRect();
    // (the edge between two pixels nearest to the pointer)
    const x = Math.round(wx0 + ((event.clientX - box.left) / box.width) * w);
    const y = Math.round(wy1 + 1 - ((event.clientY - box.top) / box.height) * h);
    onChange([
      left ? Math.max(0, Math.min(x, x1)) : x0,
      left ? x1 : Math.min(nx - 1, Math.max(x - 1, x0)),
      bottom ? Math.max(0, Math.min(y, y1)) : y0,
      bottom ? y1 : Math.min(ny - 1, Math.max(y - 1, y0)),
    ]);
  };
  return [true, false].flatMap((left) =>
    [true, false].map((bottom) => {
      const across = ((left ? x0 : x1 + 1) - wx0) / w;
      const down = (wy1 + 1 - (bottom ? y0 : y1 + 1)) / h;
      if (Math.min(across, down) < 0 || Math.max(across, down) > 1) return null;
      return (
        <span
          key={`${left}${bottom}`}
          className="map-corner"
          data-rising={left === bottom || undefined}
          style={{ left: `${100 * across}%`, top: `${100 * down}%` }}
          {...handleProps<HTMLSpanElement>((event) => moveTo(left, bottom, event))}
        />
      );
    }),
  );
}
