// The shown part of a map, and how the user zooms and moves it.
import { useState } from 'react';
import type { Region } from './pixels';

// The same part of a map when the map has another size, e.g. a render that was made again. The box
// is in the pixels of the first size, the result in those of the second.
export function rescale(
  box: Region,
  [fx, fy]: [number, number],
  [tx, ty]: [number, number],
): Region {
  if (fx === tx && fy === ty) return box;
  const [x0, x1, y0, y1] = box;
  const along = (a: number, b: number, from: number, to: number): [number, number] => {
    const first = Math.min(to - 1, Math.max(0, Math.floor((a * to) / from)));
    return [first, Math.min(to - 1, Math.max(first, Math.ceil(((b + 1) * to) / from) - 1))];
  };
  return [...along(x0, x1, fx, tx), ...along(y0, y1, fy, ty)];
}

// The shown part of a map. `cx` and `cy` are its middle, as fractions of the width and the height
// of the map. `side` is its side, as a fraction of the larger side of the map.
export interface ZoomView {
  cx: number;
  cy: number;
  side: number;
}

// A shown part that is kept outside of this hook, and the function that changes it. null shows the
// whole map.
export interface KeptZoom {
  view: ZoomView | null;
  onView: (view: ZoomView | null) => void;
}

// The shown part of a map of nx by ny pixels. The shown part is always a square on the sky,
// whatever the shape of the map, so that all maps have the same size on the page at every zoom. A
// map that is narrower than the square is in its middle, and the rest is clear. The shown part is
// kept as fractions of the map, so it stays the same when a render is made again at another size.
//
// `ratio` is the height of a pixel over its width, both on the sky. With `kept` the shown part is
// kept outside of this hook, e.g. to share it between several maps of one field. `least` is the
// smallest number of pixels across.
export function useZoom(nx: number, ny: number, ratio = 1, kept?: KeptZoom, least = 8) {
  const own = useState<ZoomView | null>(null);
  const [view, setView] = kept ? [kept.view, kept.onView] : own;
  // The width and the height of a pixel, where the shorter of the two is 1. All lengths on the sky
  // are in this unit.
  const [w, h] = ratio > 1 ? [1, ratio] : [1 / ratio, 1];
  const big = Math.max(nx * w, ny * h);
  const windowOf = ({ cx, cy, side }: { cx: number; cy: number; side: number }): Region => {
    const [across, up] = [w, h].map((size) => Math.max(1, Math.round((side * big) / size)));
    const x0 = Math.round(cx * nx - across / 2);
    const y0 = Math.round(cy * ny - up / 2);
    return [x0, x0 + across - 1, y0, y0 + up - 1];
  };
  const shown = windowOf(view ?? { cx: 0.5, cy: 0.5, side: 1 });
  // The view of a given length on the sky about a point of the map, which is given in pixels. The
  // view is null, i.e. the whole map, if the length is not smaller than the map.
  const viewOf = (length: number, mx: number, my: number) => {
    const side = Math.max(length, Math.min(least, big));
    if (side >= big) return null;
    return {
      cx: Math.min(1, Math.max(0, mx / nx)),
      cy: Math.min(1, Math.max(0, my / ny)),
      side: side / big,
    };
  };
  const zoomAt = (x: number, y: number, factor: number) => {
    // The pixel under the pointer stays at the same place on the screen
    const length = (view?.side ?? 1) * big;
    const next = Math.round(length / factor);
    const scale = next / length;
    const [px, py] = [x + 0.5, y + 0.5];
    const [mx, my] = [(shown[0] + shown[1] + 1) / 2, (shown[2] + shown[3] + 1) / 2];
    setView(viewOf(next, px + (mx - px) * scale, py + (my - py) * scale));
  };
  const zoomTo = ([bx0, bx1, by0, by1]: Region) =>
    setView(
      viewOf(
        Math.max((bx1 - bx0 + 1) * w, (by1 - by0 + 1) * h),
        (bx0 + bx1 + 1) / 2,
        (by0 + by1 + 1) / 2,
      ),
    );
  const panBy = (dx: number, dy: number) => {
    if (view === null) return;
    setView({
      ...view,
      cx: Math.min(1, Math.max(0, view.cx + dx / nx)),
      cy: Math.min(1, Math.max(0, view.cy + dy / ny)),
    });
  };
  // The buttons zoom about the middle of the shown part
  const zoomBy = (factor: number) =>
    zoomAt((shown[0] + shown[1]) / 2, (shown[2] + shown[3]) / 2, factor);
  const closest = (view?.side ?? 1) * big <= Math.min(least, big) * 1.001;
  return {
    zoomed: view !== null,
    closest,
    whole: () => setView(null),
    zoomAt,
    zoomBy,
    zoomTo,
    panBy,
    shown,
  };
}
