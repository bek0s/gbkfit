// A map as all viewers of the Studio show it. The panel has a title, the map as large as the space
// allows, and a colour bar under the map. Marks on the map show the scale and the beam. A map that
// can be cropped also has pixel numbers along its edges. The value under the pointer and the
// statistics of the selection appear in the bar at the foot of the page.
import { useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { readable, significant } from '@/shared/lib/format';
import { skyText, type Beam, type SkyFrame } from '@/shared/lib/sky';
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
import { MapSky } from './SkyMarks';
import { useStretch } from './stretch';
import type { MapLook } from './useMapLook';

// The heights of the title over the map, of the pixel numbers under it, and of the colour bar under
// them, each with its gap (px)
const OVER = 24;
const NUMBERS = 18;
const UNDER = 36;

const GESTURES = 'Wheel: zoom · drag: pan · right drag: colours · double click: whole';

export interface MapValues {
  // The values that are drawn: ny rows of nx values, the first row at the bottom
  values: Float32Array;
  // The values that are shown as numbers, if they are not the drawn values. A light that is drawn
  // on a logarithmic scale is one example.
  read?: Float32Array;
  unit: string;
}

export interface MapColours {
  range: [low: number, high: number];
  // Whether the colours diverge about the middle of the range
  diverging?: boolean;
  // The range of the colour bar, if the values are drawn on a scale and the bar shows the values
  // themselves
  bar?: { range: [low: number, high: number]; scale: Scale };
  // The name under which the stretch of the colours is kept. A viewer with several maps gives each
  // its own name.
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
  // Without a title no space is kept for one, e.g. in a pane whose head has the title
  title?: ReactNode;
  about?: ReactNode;
  // null while the map is loading
  map: MapValues | null;
  colours: MapColours;
  mask?: MapMask;
  // The beam of the data, drawn in a corner of the map
  beam?: Beam | null;
  // The length of 1 arcsec at the galaxy (kpc), for the scale bar
  kpcPerArcsec?: number | null;
  // The box that is kept of the map, and the function that changes the box. A map that can be
  // cropped shows its pixel numbers, because the box is given in pixels.
  crop?: Region | null;
  onCrop?: (box: Region) => void;
  // Whether the map is a render. A render is drawn smoothly. Its pixels change with its size, so
  // they are not named to the user.
  isRender?: boolean;
  onPick?: (pixel: Pixel) => void;
  onHover?: (pixel: Pixel | null) => void;
  label: string;
  // Shown in place of the map while there is none
  fallback?: ReactNode;
  // The marks over the map (see Marks)
  children?: ReactNode;
}) {
  const { shape, frame, zoom, selection, select, isSelecting } = look;
  const hasNumbers = onCrop !== undefined;
  // The map is drawn in a square, whatever its shape and its zoom (see useZoom)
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

// The size of a selection and the statistics of its values. The size is on the sky if the frame is
// given, and in pixels otherwise.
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

// The side of the largest square that fits in an element, less some height for what is over and
// under the square. The side is undefined until the element is measured.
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
