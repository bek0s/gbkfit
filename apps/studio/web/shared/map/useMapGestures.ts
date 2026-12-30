// What the pointer does on a map. A click picks a pixel. A drag moves the map, or draws a box if
// `onSelect` is given. A drag with the middle button, or with Space held, always moves the map. The
// wheel zooms about the pointer, and a double click shows the whole map. A drag with the right
// button stretches the colours (see stretchAt).
import { useRef, useState, type PointerEvent, type RefObject } from 'react';
import { within } from '@/shared/lib/numbers';
import { isSpaceHeld, useSpace } from '@/shared/ui/hooks/space';
import { useWheel } from '@/shared/ui/hooks/useWheel';
import { sizeOf, type MapPixels, type Pixel, type Region } from './pixels';
import { stretchAt, type Stretch } from './stretch';

// The function for each gesture. A gesture without a function does nothing.
export interface MapGestures {
  onPick?: (pixel: Pixel) => void;
  // Takes the box that a drag has drawn
  onSelect?: (box: Region) => void;
  // Takes the place under the pointer while the left button is held, in pixels from the edge of the
  // map. A drag then moves something on the map, and neither the map nor a box.
  onPlace?: (x: number, y: number) => void;
  // Moves the map by whole pixels
  onPan?: (dx: number, dy: number) => void;
  // Zooms about a pixel. A factor above 1 zooms in, and a factor below 1 zooms out.
  onZoom?: (x: number, y: number, factor: number) => void;
  onWhole?: () => void;
  onStretch?: (stretch: Stretch) => void;
  // Called when the pointer moves to another pixel, and with null when the pointer leaves the map
  // or starts a drag
  onHover?: (pixel: Pixel | null) => void;
}

// The distance in px that the pointer must move for a press to be a drag, and the zoom of one step
// of the wheel
const DRAG = 4;
const STEP = 1.25;

const [LEFT, MIDDLE, RIGHT] = [0, 1, 2];

type Point = [x: number, y: number];
type Gesture =
  // A button is pressed, but the pointer has not moved far enough for a drag
  | { kind: 'press'; from: Pixel; at: Point; pans: boolean }
  // `rest` is the fraction of a pixel that the map has not been moved by yet
  | { kind: 'pan'; at: Point; rest: Point }
  | { kind: 'box'; from: Pixel }
  | { kind: 'place' }
  | { kind: 'stretch' };

const pointOf = (event: { clientX: number; clientY: number }): Point => [
  event.clientX,
  event.clientY,
];

const boxOf = ([ax, ay]: Pixel, [bx, by]: Pixel): Region => [
  Math.min(ax, bx),
  Math.max(ax, bx),
  Math.min(ay, by),
  Math.max(ay, by),
];

export function useMapGestures(
  canvas: RefObject<HTMLCanvasElement | null>,
  { shape: [ny, nx], shown }: Pick<MapPixels, 'shape' | 'shown'>,
  { onPick, onSelect, onPlace, onPan, onZoom, onWhole, onStretch, onHover }: MapGestures,
) {
  const [x0, x1, y0, y1] = shown;
  const [across, up] = sizeOf(shown);
  const gesture = useRef<Gesture | null>(null);
  // The box that is being drawn
  const [drawn, setDrawn] = useState<Region | null>(null);
  useSpace();

  // The place of a point of the screen on the map, as fractions from the top left of the map
  const fractionsAt = ([x, y]: Point): Point => {
    const box = canvas.current!.getBoundingClientRect();
    return [(x - box.left) / box.width, (y - box.top) / box.height];
  };
  // The place of a point of the screen in the pixels of the map, the pixel there, and the nearest
  // pixel that is shown. The pixel can lie outside the map.
  const placeAt = (point: Point): Point => {
    const [fx, fy] = fractionsAt(point);
    return [x0 + fx * across, y0 + (1 - fy) * up];
  };
  const pixelAt = (point: Point): Pixel => {
    const [x, y] = placeAt(point);
    return [Math.floor(x), Math.floor(y)];
  };
  const nearestAt = (point: Point): Pixel => {
    const [x, y] = pixelAt(point);
    return [
      within(x, Math.max(Math.floor(x0), 0), Math.min(Math.ceil(x1), nx - 1)),
      within(y, Math.max(Math.floor(y0), 0), Math.min(Math.ceil(y1), ny - 1)),
    ];
  };

  const hovered = useRef<Pixel | null>(null);
  const hover = (at: Pixel | null) => {
    const isSame = at?.[0] === hovered.current?.[0] && at?.[1] === hovered.current?.[1];
    hovered.current = at;
    if (!isSame) onHover?.(at);
  };
  const hoverAt = (point: Point) => {
    const [x, y] = pixelAt(point);
    hover(x >= 0 && x < nx && y >= 0 && y < ny ? [x, y] : null);
  };
  const stretchTo = (point: Point) => {
    const next = stretchAt(...fractionsAt(point));
    if (next !== null) onStretch?.(next);
  };
  // The map follows the pointer, so the shown part moves in the opposite direction
  const panTo = (point: Point, { at, rest }: { at: Point; rest: Point }) => {
    const [fromX, fromY] = fractionsAt(at);
    const [toX, toY] = fractionsAt(point);
    const [dx, dy] = [rest[0] - (toX - fromX) * across, rest[1] + (toY - fromY) * up];
    const [wholeX, wholeY] = [Math.trunc(dx), Math.trunc(dy)];
    gesture.current = { kind: 'pan', at: point, rest: [dx - wholeX, dy - wholeY] };
    if (wholeX !== 0 || wholeY !== 0) onPan?.(wholeX, wholeY);
  };
  const end = () => {
    gesture.current = null;
    setDrawn(null);
  };

  useWheel(
    canvas,
    onZoom && ((event) => onZoom(...pixelAt(pointOf(event)), event.deltaY < 0 ? STEP : 1 / STEP)),
  );
  const handlers = {
    onPointerDown: (event: PointerEvent<HTMLCanvasElement>) => {
      const point = pointOf(event);
      if (event.button === RIGHT && onStretch) {
        gesture.current = { kind: 'stretch' };
        hover(null);
        stretchTo(point);
      } else if (event.button === LEFT && onPlace) {
        // Without this the drag would select text, and the browser would then cancel the drag
        event.preventDefault();
        gesture.current = { kind: 'place' };
        onPlace(...placeAt(point));
      } else if (event.button === LEFT || event.button === MIDDLE) {
        // By default the browser scrolls with the middle button
        if (event.button === MIDDLE) event.preventDefault();
        const pans = event.button === MIDDLE || isSpaceHeld() || onSelect === undefined;
        gesture.current = { kind: 'press', from: nearestAt(point), at: point, pans };
      } else return;
      event.currentTarget.setPointerCapture(event.pointerId);
    },
    onPointerMove: (event: PointerEvent) => {
      const point = pointOf(event);
      const now = gesture.current;
      if (now === null) {
        hoverAt(point);
      } else if (now.kind === 'place') {
        hoverAt(point);
        onPlace?.(...placeAt(point));
      } else if (now.kind === 'stretch') {
        stretchTo(point);
      } else if (now.kind === 'pan') {
        panTo(point, now);
      } else if (now.kind === 'box') {
        setDrawn(boxOf(now.from, nearestAt(point)));
      } else if (Math.hypot(point[0] - now.at[0], point[1] - now.at[1]) > DRAG) {
        // Only a drag clears the pixel under the pointer. A click keeps it, because the click picks
        // that pixel.
        hover(null);
        if (!now.pans) {
          gesture.current = { kind: 'box', from: now.from };
          setDrawn(boxOf(now.from, nearestAt(point)));
        } else if (onPan) panTo(point, { at: now.at, rest: [0, 0] });
      }
    },
    onPointerUp: (event: PointerEvent) => {
      const now = gesture.current;
      // The box ends where the pointer is let go. The drawn box may not have reached that place
      // yet.
      const at = nearestAt(pointOf(event));
      if (now?.kind === 'box') onSelect?.(boxOf(now.from, at));
      if (now?.kind === 'press' && event.button === LEFT) onPick?.(at);
      end();
    },
    onPointerCancel: end,
    onPointerLeave: () => gesture.current === null && hover(null),
    onDoubleClick: () => onWhole?.(),
    onContextMenu: (event: { preventDefault: () => void }) => onStretch && event.preventDefault(),
    onAuxClick: (event: { button: number; preventDefault: () => void }) =>
      event.button === MIDDLE && event.preventDefault(),
  };
  return { drawn, handlers };
}
