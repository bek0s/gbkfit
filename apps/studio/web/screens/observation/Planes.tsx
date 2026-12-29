// The planes of the picture of an observation (see ObservationPicture):
// a map of the sky (a galaxy as the observation sees it, on its pixels,
// or the galaxy itself), drawn in the ramps of the page, over a field
// (a window of its pixels about its centre, as wide as the field of the
// picture), with the marks of the sky (see SkyMarks), the PSF to scale
// at a corner, the lines of its pixels, and those of a slit or of
// regions; what is under the pointer shows in the bar at the foot of
// the page. A drag can move the centre of a galaxy.
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { Ellipse } from '@/entities/observation/observationOptions';
import { rampColour, rampStops, token, useColourMap, useScheme } from '@/shared/design/colours';
import { readable } from '@/shared/lib/format';
import type { SkyFrame } from '@/shared/lib/sky';
import { snap } from '@/shared/lib/values';
import {
  offsetText,
  robustRange,
  skyText,
  velocityRange,
  type Colours,
} from '@/shared/map/MapPanel';
import { Compass, SkyMarks } from '@/shared/map/SkyMarks';
import { InPlace } from '@/shared/ui/slots';

// A map of the sky: its values (ny rows of nx, the first row at the bottom),
// its pixels on the sky, how its colours span its values, whether they
// start at 0 (e.g. of light, which is not negative; the others are of
// velocities), and its unit
export interface SkyMap {
  values: Float32Array;
  nx: number;
  ny: number;
  frame: SkyFrame;
  colours: Colours;
  zero: boolean;
  unit: string;
}

// The pixels across the canvas of a plane, at most (its device pixels)
const MOST_PIXELS = 1200;

export function SkyPlane({
  map,
  range,
  width,
  psf = null,
  sharp = false,
  grid = false,
  nameOf,
  compass = false,
  picked,
  onPick,
  outline,
  marked,
  origin = [0, 0],
  centre = null,
  onCentre,
}: {
  map: SkyMap | undefined;
  // The range of its colours (see mapRange; null: none, without a map)
  range: [number, number] | null;
  // The width of the field shown (arcsec)
  width: number;
  // The PSF to draw to scale (none: none)
  psf?: Ellipse | null;
  // Whether its pixels are drawn as they are, and with their lines; and
  // the name of what is at one (none: not worth naming, e.g. of a render)
  sharp?: boolean;
  grid?: boolean;
  nameOf?: (pixel: [number, number]) => string | null;
  compass?: boolean;
  // The pixel picked (its square drawn), and what a click on one does
  picked?: [number, number] | null;
  onPick?: (pixel: [number, number]) => void;
  // Lines over it (e.g. about a slit), and those about what is picked: SVG
  // paths, from the centre of the field (x to the right, y up; arcsec)
  outline?: string;
  marked?: string;
  // The centre of the field, as the model measures positions (x, y;
  // arcsec); the centre of a galaxy (its knob drawn), and where a drag
  // puts it (none: it is not dragged)
  origin?: [number, number];
  centre?: [number, number] | null;
  onCentre?: (centre: [number, number]) => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const [side, setSide] = useState(0);
  const [pointer, setPointer] = useState<[number, number] | null>(null);
  const scheme = useScheme();
  const colourMap = useColourMap();
  useLayoutEffect(() => {
    const element = box.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => setSide(entry.contentRect.width));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  const [low, high] = range ?? [0, 1];
  // (the map in colours, a pixel of an image for each of its pixels)
  const image = useMemo(() => {
    if (!map) return null;
    const { values, nx, ny } = map;
    const stops = rampStops(map.colours !== 'sequential');
    const offscreen = document.createElement('canvas');
    offscreen.width = nx;
    offscreen.height = ny;
    const context = offscreen.getContext('2d');
    if (!context) return null;
    const data = context.createImageData(nx, ny);
    const span = high - low || 1;
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const value = values[y * nx + x];
        const at = ((ny - 1 - y) * nx + x) * 4;
        // (none: the ground of the plane shows)
        if (!Number.isFinite(value)) continue;
        // (of a map of one value, the middle of the ramp; of no light, its
        // start)
        const [r, g, b] = rampColour(stops, high > low ? (value - low) / span : map.zero ? 0 : 0.5);
        data.data.set([r, g, b, 255], at);
      }
    }
    context.putImageData(data, 0, 0);
    return offscreen;
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- drawn again in other colours
  }, [map, low, high, scheme, colourMap]);
  // (the window of its pixels shown: the field about its centre)
  const window = map ? windowOf(map, width) : null;
  useEffect(() => {
    const element = canvas.current;
    const context = element?.getContext('2d');
    if (!element || !context) return;
    const size = Math.min(MOST_PIXELS, Math.round(side * (globalThis.devicePixelRatio || 1)));
    if (element.width !== size) element.width = element.height = size;
    context.clearRect(0, 0, size, size);
    if (!image || !window || size === 0) return;
    const { x0, y0, across, up } = window;
    context.imageSmoothingEnabled = !sharp;
    // (its rows from the top: y0 is at the bottom of the window)
    context.drawImage(image, x0, map!.ny - (y0 + up), across, up, 0, 0, size, size);
    if (grid && size / Math.max(across, up) >= 6) {
      context.strokeStyle = `rgba(${token('--fg').join(', ')}, 0.12)`;
      context.lineWidth = 1;
      context.beginPath();
      for (let k = Math.ceil(x0); k <= x0 + across; k++) {
        const at = Math.round(((k - x0) / across) * size) + 0.5;
        context.moveTo(at, 0);
        context.lineTo(at, size);
      }
      for (let k = Math.ceil(y0); k <= y0 + up; k++) {
        const at = Math.round((1 - (k - y0) / up) * size) + 0.5;
        context.moveTo(0, at);
        context.lineTo(size, at);
      }
      context.stroke();
    }
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- as the window changes, a new one each time
  }, [image, window?.x0, window?.y0, window?.across, window?.up, side, sharp, grid, map, scheme]);
  const pixelAt = (
    event: React.PointerEvent<HTMLElement> | React.MouseEvent<HTMLElement>,
  ): [number, number] | null => {
    if (!map || !window) return null;
    const rect = event.currentTarget.getBoundingClientRect();
    const fx = (event.clientX - rect.left) / rect.width;
    const fy = 1 - (event.clientY - rect.top) / rect.height;
    const x = Math.floor(window.x0 + fx * window.across);
    const y = Math.floor(window.y0 + fy * window.up);
    return x >= 0 && y >= 0 && x < map.nx && y < map.ny ? [x, y] : null;
  };
  // (the centre of the galaxy where the pointer is: x to the right, west,
  // y up, north; see Compass)
  const centreAt = (event: React.PointerEvent<HTMLElement>): [number, number] => {
    const rect = event.currentTarget.getBoundingClientRect();
    const span: [number, number] = [0, width];
    return [
      snap(origin[0] + ((event.clientX - rect.left) / rect.width - 0.5) * width, span),
      snap(origin[1] + (0.5 - (event.clientY - rect.top) / rect.height) * width, span),
    ];
  };
  return (
    <div
      ref={box}
      role="presentation"
      className="ob-plane"
      title={onCentre ? 'Drag to move the galaxy (only for the picture, not saved)' : undefined}
      data-picks={onPick || onCentre ? true : undefined}
      onPointerDown={
        onCentre &&
        ((event) => {
          // (no text selected by the drag, which would cancel it)
          event.preventDefault();
          event.currentTarget.setPointerCapture(event.pointerId);
          onCentre(centreAt(event));
        })
      }
      onPointerMove={(event) => {
        setPointer(pixelAt(event));
        if (onCentre && event.buttons & 1) onCentre(centreAt(event));
      }}
      onPointerLeave={() => setPointer(null)}
      onClick={(event) => {
        const at = pixelAt(event);
        if (at && onPick) onPick(at);
      }}
    >
      <canvas ref={canvas} aria-label="The map" />
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
        {picked && map && window && (
          <rect
            className="map-mark"
            x={((picked[0] - window.x0) / window.across) * 100}
            y={100 - ((picked[1] + 1 - window.y0) / window.up) * 100}
            width={100 / window.across}
            height={100 / window.up}
          />
        )}
        <g transform={`translate(50 50) scale(${100 / width} ${-100 / width})`}>
          {outline && <path className="ob-outline-halo" d={outline} />}
          {outline && <path className="ob-outline" d={outline} />}
          {marked && <path className="map-mark" d={marked} />}
        </g>
        {centre && (
          <circle
            className="ob-centre"
            cx={((centre[0] - origin[0]) / width + 0.5) * 100}
            cy={(0.5 - (centre[1] - origin[1]) / width) * 100}
            r={1.6}
          />
        )}
      </svg>
      {map && (
        <SkyMarks frame={map.frame} across={width / Math.abs(map.frame.step[0])} beam={psf} />
      )}
      {compass && <Compass rota={map?.frame.rota} />}
      {map && pointer && (
        <InPlace name="readout">
          {[
            nameOf?.(pointer),
            skyText(pointer, map.frame),
            valueText(map, pointer),
            centre && `centre ${offsetText(centre, 4)}`,
          ]
            .filter(Boolean)
            .join(' · ')}
        </InPlace>
      )}
    </div>
  );
}

function valueText({ values, nx, unit }: SkyMap, [x, y]: [number, number]): string {
  const value = values[y * nx + x];
  return Number.isFinite(value) ? `${readable(value, 4)}${unit ? ` ${unit}` : ''}` : 'no value';
}

// The window of the pixels of a map shown: a square of the field's width
// on the sky about its centre, from its lower left corner (fractional),
// and the pixels it has across and up
function windowOf(
  { nx, ny, frame }: SkyMap,
  width: number,
): { x0: number; y0: number; across: number; up: number } {
  const [across, up] = frame.step.map((step) => Math.max(1, width / Math.abs(step)));
  return { x0: (nx - across) / 2, y0: (ny - up) / 2, across, up };
}

// The range of the colours of a map: the robust range of its values (see
// robustRange), from 0 for one that starts at 0; none of a map without
// values
export function mapRange(map: SkyMap | undefined): [number, number] | null {
  if (!map || !map.values.some(Number.isFinite)) return null;
  const range = robustRange(map.values, map.colours);
  return map.zero ? [0, Math.max(range[1], 0)] : velocityRange(range);
}
