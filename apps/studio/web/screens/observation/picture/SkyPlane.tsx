import {
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type MouseEvent,
  type PointerEvent,
} from 'react';
import type { Ellipse } from '@/entities/observation/observationOptions';
import { rgb, useRamp } from '@/shared/design/ramp';
import { useTokens } from '@/shared/design/tokens';
import { readable } from '@/shared/lib/format';
import { offsetText, skyText } from '@/shared/lib/sky';
import { snap } from '@/shared/lib/values';
import { setInk } from '@/shared/map/ink';
import { paintRaster } from '@/shared/map/paint';
import type { Pixel } from '@/shared/map/pixels';
import { Compass, SkyMarks } from '@/shared/map/SkyMarks';
import { InPlace } from '@/shared/ui/slots';
import type { Range, SkyMap } from './skyMap';
import styles from './SkyPlane.module.css';

// The device pixels across the canvas, at most
const MOST_PIXELS = 1200;

// The lines of the pixels are drawn while a pixel is at least this wide, in device
// pixels
const LEAST_GRID = 6;

type Position = [x: number, y: number];

// A map of the sky over a square field about its centre, whether or not the map
// fills it, with the marks of the sky, the PSF to scale at a corner, the lines of its
// pixels, and those of a slit or of regions. What is under the pointer shows in the
// bar at the foot of the page. A drag can move the centre of a galaxy.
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
  // That of its colours
  range: Range | null;
  // Of the field, arcsec
  width: number;
  psf?: Ellipse | null;
  // Whether its pixels are drawn as they are, not smoothed, and with their lines
  sharp?: boolean;
  grid?: boolean;
  // What is at a pixel, if that is worth a name, as it is not of a render
  nameOf?: (pixel: Pixel) => string | null;
  compass?: boolean;
  // The pixel that is marked, and what a click on one does
  picked?: Pixel | null;
  onPick?: (pixel: Pixel) => void;
  // Lines over it, and those about what is picked: paths from the centre of the
  // field, x to the right and y up, arcsec
  outline?: string;
  marked?: string;
  // The centre of the field as the model measures positions, arcsec; the centre of
  // the galaxy, marked, and what a drag does with where it puts it
  origin?: Position;
  centre?: Position | null;
  onCentre?: (centre: Position) => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [side, setSide] = useState(0);
  useLayoutEffect(() => {
    const element = box.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => setSide(entry.contentRect.width));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  // The map in colours, one pixel for each of its pixels
  const [low, high] = range ?? [0, 1];
  const ramp = useRamp(map !== undefined && map.colours !== 'sequential');
  const image = useMemo(() => {
    if (!map) return null;
    const offscreen = document.createElement('canvas');
    paintRaster(offscreen, map, { ramp, range: [low, high] });
    return offscreen;
  }, [map, low, high, ramp]);
  const window = useMemo(() => map && windowOf(map, width), [map, width]);
  const canvas = useRef<HTMLCanvasElement>(null);
  const tokens = useTokens();
  useEffect(() => {
    const context = canvas.current?.getContext('2d');
    if (!context) return;
    const size = Math.min(MOST_PIXELS, Math.round(side * (globalThis.devicePixelRatio || 1)));
    const element = context.canvas;
    if (element.width !== size) element.width = element.height = size;
    context.clearRect(0, 0, size, size);
    if (size === 0) return;
    if (!image || !window) return setInk(element, tokens);
    const { x0, y0, across, up } = window;
    context.imageSmoothingEnabled = !sharp;
    // The rows of the image are from the top
    context.drawImage(image, x0, image.height - (y0 + up), across, up, 0, 0, size, size);
    if (grid && size / Math.max(across, up) >= LEAST_GRID)
      drawGrid(context, window, `rgba(${rgb(tokens.fg).join(', ')}, 0.12)`);
    setInk(element, tokens);
  }, [image, window, side, sharp, grid, tokens]);

  const [pointer, setPointer] = useState<Pixel | null>(null);
  const pixelAt = (event: MouseEvent<HTMLElement>): Pixel | null => {
    if (!map || !window) return null;
    const [fx, fy] = placeOf(event);
    const x = Math.floor(window.x0 + fx * window.across);
    const y = Math.floor(window.y0 + fy * window.up);
    return x >= 0 && y >= 0 && x < map.nx && y < map.ny ? [x, y] : null;
  };
  // The position on the sky, x to the right, which is west, and y up, north
  const positionAt = (event: MouseEvent<HTMLElement>): Position => {
    const [fx, fy] = placeOf(event);
    const span: [number, number] = [0, width];
    return [snap(origin[0] + (fx - 0.5) * width, span), snap(origin[1] + (fy - 0.5) * width, span)];
  };
  const startDrag = (event: PointerEvent<HTMLElement>) => {
    // The drag would select text, which would cancel it
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    onCentre?.(positionAt(event));
  };
  return (
    <div
      ref={box}
      role="presentation"
      className={styles.plane}
      title={onCentre ? 'Drag to move the galaxy (only for the picture, not saved)' : undefined}
      data-picks={onPick || onCentre ? true : undefined}
      onPointerDown={onCentre && startDrag}
      onPointerMove={(event) => {
        setPointer(pixelAt(event));
        if (onCentre && event.buttons & 1) onCentre(positionAt(event));
      }}
      onPointerLeave={() => setPointer(null)}
      onClick={(event) => {
        const at = pixelAt(event);
        if (at && onPick) onPick(at);
      }}
    >
      <canvas ref={canvas} aria-label="The map" data-drawing />
      <svg
        className={styles.marks}
        viewBox="0 0 100 100"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        {picked && window && (
          <rect
            className={styles.mark}
            x={((picked[0] - window.x0) / window.across) * 100}
            y={100 - ((picked[1] + 1 - window.y0) / window.up) * 100}
            width={100 / window.across}
            height={100 / window.up}
          />
        )}
        <g transform={`translate(50 50) scale(${100 / width} ${-100 / width})`}>
          {outline && <path className={styles.halo} d={outline} />}
          {outline && <path className={styles.outline} d={outline} />}
          {marked && <path className={styles.mark} d={marked} />}
        </g>
        {centre && (
          <circle
            className={styles.centre}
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

// Where the pointer is on a plane, from its lower left corner, as fractions of it
function placeOf({ currentTarget, clientX, clientY }: MouseEvent<HTMLElement>): Position {
  const { left, top, width, height } = currentTarget.getBoundingClientRect();
  return [(clientX - left) / width, 1 - (clientY - top) / height];
}

// The pixels of a map that a field shows: from a corner, the lower left, which can be
// within a pixel or out of the map, and so many across and up
interface Window {
  x0: number;
  y0: number;
  across: number;
  up: number;
}

function windowOf({ nx, ny, frame }: SkyMap, width: number): Window {
  const [across, up] = frame.step.map((step) => Math.max(1, width / Math.abs(step)));
  return { x0: (nx - across) / 2, y0: (ny - up) / 2, across, up };
}

// The lines between the pixels of a window, over a square canvas
function drawGrid(
  context: CanvasRenderingContext2D,
  { x0, y0, across, up }: Window,
  colour: string,
) {
  const size = context.canvas.width;
  context.strokeStyle = colour;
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

function valueText({ values, nx, unit }: SkyMap, [x, y]: Pixel): string {
  const value = values[y * nx + x];
  return Number.isFinite(value) ? `${readable(value, 4)}${unit ? ` ${unit}` : ''}` : 'no value';
}
