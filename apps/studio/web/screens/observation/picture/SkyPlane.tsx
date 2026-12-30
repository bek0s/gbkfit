import { useElementSize } from '@mantine/hooks';
import { useEffect, useMemo, useRef, useState } from 'react';
import { rgb, useRamp } from '@/shared/design/ramp';
import { useTokens } from '@/shared/design/tokens';
import { readable } from '@/shared/lib/format';
import { offsetText, skyText, type Ellipse } from '@/shared/lib/sky';
import { snap } from '@/shared/lib/values';
import { setInk } from '@/shared/map/ink';
import { Marks, PixelMark } from '@/shared/map/Marks';
import { paintRaster } from '@/shared/map/paint';
import { MapPixelsContext, sizeOf, type MapPixels, type Pixel } from '@/shared/map/pixels';
import { Compass, SkyMarks } from '@/shared/map/SkyMarks';
import { useMapGestures } from '@/shared/map/useMapGestures';
import { InSlot } from '@/shared/ui/slots';
import type { ColourRange, SkyMap } from './skyMap';
import styles from './SkyPlane.module.css';

// The device pixels across the canvas, at most
const MOST_PIXELS = 1200;

// The lines of the pixels are drawn while a pixel is at least this wide, in device
// pixels
const LEAST_GRID = 6;

// The radius of the mark of the centre of a galaxy, as a fraction of the field
const CENTRE = 0.016;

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
  range: ColourRange | null;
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
  const { ref: box, width: side } = useElementSize();

  // The map in colours, one pixel for each of its pixels
  const [low, high] = range ?? [0, 1];
  const ramp = useRamp(map !== undefined && map.colours !== 'sequential');
  const image = useMemo(() => {
    if (!map) return null;
    const offscreen = document.createElement('canvas');
    paintRaster(offscreen, map, { ramp, range: [low, high] });
    return offscreen;
  }, [map, low, high, ramp]);
  const pixels = useMemo(() => fieldOf(map, width), [map, width]);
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
    if (!image) return setInk(element, tokens);
    const [x0, , , y1] = pixels.shown;
    const [across, up] = sizeOf(pixels.shown);
    context.imageSmoothingEnabled = !sharp;
    // The rows of the image are from the top
    context.drawImage(image, x0, image.height - 1 - y1, across, up, 0, 0, size, size);
    if (grid && size / Math.max(across, up) >= LEAST_GRID)
      drawGrid(context, pixels, `rgba(${rgb(tokens.fg).join(', ')}, 0.12)`);
    setInk(element, tokens);
  }, [image, pixels, side, sharp, grid, tokens]);

  const [pointer, setPointer] = useState<Pixel | null>(null);
  const [across, up] = sizeOf(pixels.shown);
  const [middleX, middleY] = [pixels.shape[1] / 2, pixels.shape[0] / 2];
  // The arcsec of a pixel across and up, and the position on the sky of a place on the map,
  // x to the right, which is west, and y up, north
  const [stepX, stepY] = [width / across, width / up];
  const positionAt = (x: number, y: number): Position => [
    snap(origin[0] + (x - middleX) * stepX, [0, width]),
    snap(origin[1] + (y - middleY) * stepY, [0, width]),
  ];
  const { handlers } = useMapGestures(canvas, pixels, {
    onHover: setPointer,
    // Of a pixel of the map: the field can reach beyond it
    onPick: onPick && (() => map && pointer && onPick(pointer)),
    onPlace: onCentre && ((x, y) => onCentre(positionAt(x, y))),
  });
  return (
    <div
      ref={box}
      className={styles.plane}
      title={onCentre ? 'Drag to move the galaxy (only for the picture, not saved)' : undefined}
      data-picks={onPick || onCentre ? true : undefined}
    >
      <canvas ref={canvas} aria-label="The map" data-drawing {...handlers} />
      <MapPixelsContext value={pixels}>
        <Marks>
          {picked && map && <PixelMark at={picked} />}
          <g transform={`translate(${middleX} ${middleY}) scale(${1 / stepX} ${-1 / stepY})`}>
            {outline && <path className={styles.halo} d={outline} />}
            {outline && <path className={styles.outline} d={outline} />}
            {marked && <path className={styles.mark} d={marked} />}
          </g>
          {centre && (
            <ellipse
              className={styles.centre}
              cx={middleX + (centre[0] - origin[0]) / stepX}
              cy={middleY - (centre[1] - origin[1]) / stepY}
              rx={CENTRE * across}
              ry={CENTRE * up}
            />
          )}
        </Marks>
      </MapPixelsContext>
      {map && (
        <SkyMarks frame={map.frame} across={width / Math.abs(map.frame.step[0])} beam={psf} />
      )}
      {compass && <Compass rota={map?.frame.rota} />}
      {map && pointer && (
        <InSlot name="readout">
          {[
            nameOf?.(pointer),
            skyText(pointer, map.frame),
            valueText(map, pointer),
            centre && `centre ${offsetText(centre, 4)}`,
          ]
            .filter(Boolean)
            .join(' · ')}
        </InSlot>
      )}
    </div>
  );
}

// The pixels of a map that a square field about its centre shows, so many arcsec wide: it
// can start within one, or reach beyond the map. Without a map yet, a hundred.
function fieldOf(map: SkyMap | undefined, width: number): MapPixels {
  const { nx, ny } = map ?? { nx: 100, ny: 100 };
  const [across, up] = map
    ? map.frame.step.map((step) => Math.max(1, width / Math.abs(step)))
    : [nx, ny];
  const [x0, y0] = [(nx - across) / 2, (ny - up) / 2];
  return { shape: [ny, nx], shown: [x0, x0 + across - 1, y0, y0 + up - 1], selection: null };
}

// The lines between the pixels of a field, over a square canvas
function drawGrid(context: CanvasRenderingContext2D, { shown }: MapPixels, colour: string) {
  const size = context.canvas.width;
  const [x0, , y0] = shown;
  const [across, up] = sizeOf(shown);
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
