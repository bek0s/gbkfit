// The part of a map that is shown, and how it zooms and pans.
import { useState } from 'react';

// A box of pixels of a map: x0, x1, y0, y1, inclusive
export type Region = [number, number, number, number];

// A box of pixels of a map of one size in those of another (e.g. a render
// made again at another size): the same part of it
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

// The part of a map that is shown: its middle, as fractions of the width
// and the height of the map, and its side, of the larger side of the map
export interface ZoomView {
  cx: number;
  cy: number;
  side: number;
}

// The part shown as something else keeps it (null: the map whole), and how
// it changes
export interface KeptZoom {
  view: ZoomView | null;
  onView: (view: ZoomView | null) => void;
}

// The view of a map of nx by ny pixels, of a ratio of their height to
// their width on the sky: a window of its pixels, square on the sky (as
// wide as its larger side, about its middle, when it is shown whole), so
// that every map, whatever its shape, is shown in the same square, which
// keeps its size as it zooms; a map narrower than it is in its middle,
// the rest clear. How the wheel zooms it about a pixel (by a factor, at
// least LEAST pixels across), how it zooms to a box (the box in its
// middle), and how a drag pans it (its middle kept on the map). It is kept
// (here, or by what the map is of, e.g. several maps of one field) as
// fractions of the map, so that it stays as the map is made again at
// another size (e.g. a render).
export function useZoom(nx: number, ny: number, ratio = 1, kept?: KeptZoom, least = 8) {
  const own = useState<ZoomView | null>(null);
  const [view, setView] = kept ? [kept.view, kept.onView] : own;
  // (the width and the height of a pixel, in units of the shorter: lengths
  // on the sky are in it)
  const [w, h] = ratio > 1 ? [1, ratio] : [1 / ratio, 1];
  const big = Math.max(nx * w, ny * h);
  const windowOf = ({ cx, cy, side }: { cx: number; cy: number; side: number }): Region => {
    const [across, up] = [w, h].map((size) => Math.max(1, Math.round((side * big) / size)));
    const x0 = Math.round(cx * nx - across / 2);
    const y0 = Math.round(cy * ny - up / 2);
    return [x0, x0 + across - 1, y0, y0 + up - 1];
  };
  const shown = windowOf(view ?? { cx: 0.5, cy: 0.5, side: 1 });
  // (a view as wide as a length about a point of the map, in pixels; none
  // if it is as wide as the map, or wider)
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
    // (the pixel under the pointer kept where it is on the screen)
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
  // (about the middle of what is shown, by the buttons)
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
