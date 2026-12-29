// A map of values on a canvas, coloured over a range: sequentially, or
// diverging about its middle. It shows some of its pixels, takes the gestures
// that it is given (see useMapGestures), and has the marks that are drawn over
// it as its children, which know its pixels (see Marks). A pixel without a value,
// or masked, has the colour of the panel.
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

// The pixels that are not drawn
export interface MapMask {
  // The lowest and the highest of the values kept (an end null: none)
  kept?: [low: number | null, high: number | null] | null;
  // Those left out (1), as the values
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
  // ny rows of nx, the first at the bottom, as on the sky
  values: Float32Array;
  shape: [ny: number, nx: number];
  // The pixels shown (all of them, by default), which can reach beyond the map
  shown?: Region;
  range: [low: number, high: number];
  diverging?: boolean;
  stretch?: Stretch;
  mask?: MapMask;
  selection?: Region | null;
  // Whether it is drawn smoothly, not each pixel as it is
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
