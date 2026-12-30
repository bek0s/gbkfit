// A map of values, drawn in colours on a canvas. The colours are sequential, or diverge about the
// middle of their range. The component can show a part of the map. It handles the gestures for
// which it is given a function (see useMapGestures). Its children are marks that are drawn over the
// map (see Marks). A pixel without a value, or a masked pixel, has the colour of the panel.
import { useEffect, useRef, type ReactNode } from 'react';
import { packed, rgb, useRamp } from '@/shared/design/ramp';
import { useTokens } from '@/shared/design/tokens';
import styles from './MapView.module.css';
import { setInk } from './ink';
import { Marks, OutOf, SelectionMark } from './Marks';
import { paintRaster } from './paint';
import { MapPixelsContext, type MapPixels, type Region } from './pixels';
import { UNSTRETCHED, type Stretch } from './stretch';
import { useMapGestures, type MapGestures } from './useMapGestures';

// The pixels that are left out of the drawing
export interface MapMask {
  // The lowest and the highest value that are drawn; null for an end without a limit
  kept?: [low: number | null, high: number | null] | null;
  // 1 for each pixel that is left out, in the order of the values
  out?: Uint8Array | null;
}

export function MapView({
  values,
  shape: [ny, nx],
  shown = [0, nx - 1, 0, ny - 1],
  range: [low, high],
  diverging = false,
  stretch = UNSTRETCHED,
  mask: { kept, out } = {},
  selection = null,
  isSmooth = false,
  label,
  children,
  ...gestures
}: MapGestures & {
  // ny rows of nx values, the first row at the bottom, as on the sky
  values: Float32Array;
  shape: [ny: number, nx: number];
  // The box of pixels that is shown. It can reach beyond the map. By default the whole map is
  // shown.
  shown?: Region;
  range: [low: number, high: number];
  diverging?: boolean;
  stretch?: Stretch;
  mask?: MapMask;
  selection?: Region | null;
  // Whether the map is drawn smoothly instead of as squares of one colour
  isSmooth?: boolean;
  label: string;
  children?: ReactNode;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [x0, x1, y0, y1] = shown;
  const [keptLow, keptHigh] = kept ?? [null, null];
  const ramp = useRamp(diverging);
  const tokens = useTokens();
  useEffect(() => {
    const isWhole = !out && keptLow === null && keptHigh === null;
    const isShown = (value: number, i: number) =>
      !out?.[i] &&
      (keptLow === null || value >= keptLow) &&
      (keptHigh === null || value <= keptHigh);
    paintRaster(
      canvas.current!,
      { values, nx, ny },
      {
        ramp,
        range: [low, high],
        stretch,
        ground: packed(rgb(tokens.panel2)),
        window: [x0, x1, y0, y1],
        isShown: isWhole ? undefined : isShown,
      },
    );
    setInk(canvas.current!, tokens);
  }, [values, nx, ny, ramp, tokens, low, high, stretch, keptLow, keptHigh, out, x0, x1, y0, y1]);
  const { drawn, handlers } = useMapGestures(canvas, { shape: [ny, nx], shown }, gestures);
  const box = drawn ?? selection;
  const pixels: MapPixels = { shape: [ny, nx], shown, selection: box };
  return (
    <div className={styles.map}>
      <canvas
        ref={canvas}
        className={styles.canvas}
        aria-label={label}
        data-drawing
        data-smooth={isSmooth || undefined}
        data-selects={gestures.onSelect ? true : undefined}
        {...handlers}
      />
      <MapPixelsContext value={pixels}>
        {box && (
          <Marks>
            <OutOf box={box} />
            <SelectionMark box={box} />
          </Marks>
        )}
        {children}
      </MapPixelsContext>
    </div>
  );
}
