// A map as every viewer of the Studio shows it, the same on every screen: its
// title over it, the map, as large as its place allows, with its marks of the
// sky, or where places are set by them, the numbers of its pixels at its edges,
// and its colour bar under it. What the pointer is over shows in the bar at the
// foot of the page, beside the selection.
import { useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { readable, significant } from '@/shared/lib/format';
import { skyText, type SkyFrame } from '@/shared/lib/sky';
import { IconButton } from '@/shared/ui/button/IconButton';
import { ClearIcon } from '@/shared/ui/icons/icons';
import { InPlace, useSelectionPlace } from '@/shared/ui/slots';
import { FigureTitle } from '@/shared/ui/view/FigureTitle';
import { ColourBar } from './ColourBar';
import { Crop } from './Handles';
import styles from './MapPanel.module.css';
import { MapView, type MapMask } from './MapView';
import { PixelNumbers } from './PixelNumbers';
import { sizeOf, type Pixel, type Region } from './pixels';
import { regionStats, statsText } from './regions';
import type { Scale } from './scale';
import { MapSky, type Beam } from './SkyMarks';
import { useStretch } from './stretch';
import type { MapLook } from './useMapLook';

// The heights of the title over a map, and of the numbers of its pixels and its
// colour bar under it, each with its gap (px)
const OVER = 24;
const NUMBERS = 18;
const UNDER = 36;

const GESTURES = 'Wheel: zoom · drag: pan · right drag: colours · double click: whole';

export interface MapValues {
  // As they are drawn (ny rows of nx, the first at the bottom)
  values: Float32Array;
  // As they are read under the pointer and in the selection, if not so, e.g. of a
  // light drawn on a scale
  read?: Float32Array;
  unit: string;
}

export interface MapColours {
  range: [low: number, high: number];
  // About the middle of the range
  diverging?: boolean;
  // That of the colour bar, if not that of the colours, of a light drawn on a
  // scale
  bar?: { range: [low: number, high: number]; scale: Scale };
  // What their stretch is kept for, e.g. each map
  stretchKey: string;
}

export function MapPanel({
  look,
  title,
  about,
  map,
  colours: { range, diverging, bar, stretchKey },
  mask,
  beam = null,
  kpcPerArcsec,
  crop = null,
  onCrop,
  isRender = false,
  onPick,
  onHover,
  label,
  fallback,
  children,
}: {
  look: MapLook;
  // (none: no room is kept for it, e.g. in a pane whose head names it)
  title?: ReactNode;
  about?: ReactNode;
  // (null: not read yet)
  map: MapValues | null;
  colours: MapColours;
  mask?: MapMask;
  // The beam of the data, drawn in its corner
  beam?: Beam | null;
  // The length of an arcsec at the galaxy, said at the scale bar
  kpcPerArcsec?: number | null;
  // What is kept of it, the rest dimmed, and what changes that: then it has the
  // numbers of its pixels, by which places are set
  crop?: Region | null;
  onCrop?: (box: Region) => void;
  // Whether it is a render, drawn smoothly, whose pixels change with its size and
  // are not worth naming
  isRender?: boolean;
  onPick?: (pixel: Pixel) => void;
  onHover?: (pixel: Pixel | null) => void;
  label: string;
  // What shows without a map
  fallback?: ReactNode;
  // What is drawn over it (see Marks)
  children?: ReactNode;
}) {
  const { shape, frame, zoom, selection, select, isSelecting } = look;
  const hasNumbers = onCrop !== undefined;
  // (a square, the same for every map, whatever its shape, and as it zooms: see
  // useZoom)
  const { stage, side } = useSquare(UNDER + (title ? OVER : 0) + (hasNumbers ? NUMBERS : 0));
  const stretching = useStretch(stretchKey);
  const [hover, setHover] = useState<Pixel | null>(null);
  const [saysSelection, toFront] = useSelectionPlace(selection !== null);
  return (
    <div
      className={styles.panel}
      data-part="map-panel"
      data-numbers={hasNumbers || undefined}
      ref={stage}
    >
      {!map && fallback}
      {map && side !== undefined && (
        <figure className={styles.figure} style={{ width: side }}>
          {title && <FigureTitle title={title} about={hasNumbers ? inPixels(about) : about} />}
          <div className={styles.map} title={GESTURES} style={{ height: side }}>
            <MapView
              values={map.values}
              shape={shape}
              shown={zoom.shown}
              range={range}
              diverging={diverging}
              mask={mask}
              selection={selection}
              isSmooth={isRender}
              onPick={onPick}
              onSelect={isSelecting ? select : undefined}
              onZoom={zoom.zoomAt}
              onPan={zoom.panBy}
              onWhole={zoom.whole}
              onHover={(at) => {
                setHover(at);
                if (at) toFront();
                onHover?.(at);
              }}
              {...stretching}
              label={label}
            >
              {crop && <Crop box={crop} onChange={onCrop} />}
              {frame && <MapSky sky={{ frame, beam }} kpcPerArcsec={kpcPerArcsec} />}
              {hasNumbers && <PixelNumbers />}
              {children}
            </MapView>
          </div>
          <ColourBar
            range={bar?.range ?? range}
            scale={bar?.scale}
            diverging={diverging}
            unit={map.unit}
            {...stretching}
          />
        </figure>
      )}
      {map && selection !== null && saysSelection && (
        <InPlace name="selection">
          <span>{selectionText(selection, map, shape[1], isRender ? frame : null)}</span>
          <IconButton size="small" label="Clear the selection (Esc)" onClick={() => select(null)}>
            <ClearIcon />
          </IconButton>
        </InPlace>
      )}
      {hover !== null && (
        <InPlace name="readout">
          {[
            !isRender && `Pixel ${hover[0]}, ${hover[1]}`,
            frame && skyText(hover, frame),
            valueText(map, hover[1] * shape[1] + hover[0]),
          ]
            .filter(Boolean)
            .join(' · ')}
        </InPlace>
      )}
    </div>
  );
}

const inPixels = (about: ReactNode) => (
  <>
    {about}
    {about && ', '}in pixels
  </>
);

function valueText(map: MapValues | null, index: number): string {
  const value = map && (map.read ?? map.values)[index];
  return Number.isFinite(value)
    ? `${readable(value!, 4)}${map!.unit ? ` ${map!.unit}` : ''}`
    : 'no value';
}

// The size of a selection, in pixels, or else on the sky, and the statistics of
// the values in it
function selectionText(
  box: Region,
  { values, read = values, unit }: MapValues,
  nx: number,
  sky: SkyFrame | null,
): string {
  const [across, up] = sizeOf(box);
  const size = sky
    ? [across * sky.step[0], up * sky.step[1]]
        .map((x) => `${significant(Math.abs(x), 3)}″`)
        .join(' × ')
    : `${across} × ${up} px`;
  return `${size} · ${statsText(regionStats(read, nx, box), unit, across * up)}`;
}

// The side of the largest square in the space of a stage, less what is over and
// under it (undefined until the stage is measured)
function useSquare(room: number) {
  const stage = useRef<HTMLDivElement>(null);
  const [side, setSide] = useState<number>();
  useLayoutEffect(() => {
    const element = stage.current;
    if (!element) return;
    const observer = new ResizeObserver(([{ contentRect }]) =>
      setSide(Math.max(0, Math.floor(Math.min(contentRect.width, contentRect.height - room)))),
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [room]);
  return { stage, side };
}
