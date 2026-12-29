// A map of values as every viewer of the Studio shows it, the same on every
// screen (the data of a dataset, a channel or a moment of a cube, a galaxy
// as it is or as an observation sees it, the data of an observation): its
// name over it, the map, as large as its place allows, with its marks of
// the sky (see SkyMarks), or, where places are set by them, the numbers of
// its pixels at its edges, and its colour bar under it. What the pointer is
// over (its pixel, its place on the sky in arcsec from the reference
// pixel, as xpos and ypos are measured, and its value) shows in the bar at
// the foot of the page, beside the selection, with the statistics of the
// map in it and a button that clears it (of several maps, that of the last
// one under the pointer).
//
// Its gestures (see MapView): the wheel zooms about the pointer, a drag
// pans the map zoomed, a drag with the right button stretches its
// colours, a double click shows it whole, a click picks a pixel (if the
// viewer has a use for one). How it is looked at (its zoom, its selection)
// is that of its viewer (see useMapLook), whose tools change it too: the
// field (see MapField), and the tool that selects (see SelectTools), a
// button, pressed while it is on, which makes a drag draw a box instead:
// one box, the selection, which the next replaces; the button at its
// statistics, or Esc, clears it.
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { UNSTRETCHED, useStretches } from '@/shared/design/colours';
import { readable, significant, ticks } from '@/shared/lib/format';
import { pixelRatio, skyOf, type SkyFrame } from '@/shared/lib/sky';
import { IconButton } from '@/shared/ui/button/buttons';
import { ClearIcon, SelectIcon, ZoomSelectionIcon } from '@/shared/ui/icons/icons';
import { InPlace, useSelectionPlace } from '@/shared/ui/slots';
import { FieldTool, ToolButton } from '@/shared/ui/view/views';
import { ColourBar, type Scale } from './ColourBar';
import { MapView, rescale, useZoom, type KeptZoom, type Region } from './MapView';
import { regionStats, statsText } from './regions';
import { SkyMarks, type Beam } from './SkyMarks';

// The heights of the name over a map, and of the numbers of its pixels and
// its colour bar under it, each with its gap
const OVER = 24;
const NUMBERS = 18;
const UNDER = 36;

const GESTURES = 'Wheel: zoom · drag: pan · right drag: colours · double click: whole';

// How the maps of a viewer are looked at: the part of them shown, the
// selection (one box of pixels: that of the viewer, if it keeps one, or
// else its own), and whether a drag selects one; kept as the viewer shows
// another map of the same field (or its zoom, by what several maps share
// it with: see KeptZoom)
interface MapLook {
  shape: [number, number];
  frame: SkyFrame | null;
  zoom: ReturnType<typeof useZoom>;
  selection: Region | null;
  select: (box: Region | null) => void;
  selecting: boolean;
  setSelecting: (on: boolean) => void;
}

export function useMapLook(
  shape: [number, number],
  frame: SkyFrame | null,
  kept?: { selection: Region | null; onSelection: (selection: Region | null) => void },
  keptZoom?: KeptZoom,
): MapLook {
  const [ny, nx] = shape;
  const zoom = useZoom(nx, ny, pixelRatio(frame), keptZoom);
  const [selecting, setSelecting] = useState(false);
  // (its own is kept with the shape it is of, e.g. of a render made again
  // at another size)
  const [own, setOwn] = useState<{ box: Region; of: [number, number] } | null>(null);
  const selection = kept ? kept.selection : own && rescale(own.box, own.of, [nx, ny]);
  const select = (box: Region | null) =>
    kept ? kept.onSelection(box) : setOwn(box && { box, of: [nx, ny] });
  // (Esc clears it)
  const clear = useRef(() => {});
  clear.current = () => select(null);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => event.key === 'Escape' && clear.current();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
  return { shape, frame, zoom, selection, select, selecting, setSelecting };
}

// The tools of a selection: what makes a drag draw it, and what shows it
// as large as the map
export function SelectTools({
  look: { selecting, setSelecting, selection, zoom },
}: {
  look: MapLook;
}) {
  return (
    <span className="tool-group">
      <ToolButton
        label={selecting ? 'Select: on (a drag draws a box)' : 'Select a box of the map'}
        pressed={selecting}
        onClick={() => setSelecting(!selecting)}
      >
        <SelectIcon />
      </ToolButton>
      <ToolButton
        label="Zoom to the selection"
        disabled={selection === null}
        onClick={() => selection && zoom.zoomTo(selection)}
      >
        <ZoomSelectionIcon />
      </ToolButton>
    </span>
  );
}

// The field of the maps, in arcsec (in pixels, if their size on the sky is
// not known)
export function MapField({ look: { zoom, frame } }: { look: Pick<MapLook, 'zoom' | 'frame'> }) {
  const [x0, x1] = zoom.shown;
  const across = x1 - x0 + 1;
  return (
    <FieldTool
      text={frame ? `${significant(across * Math.abs(frame.step[0]), 3)}″` : `${across} px`}
      whole="The whole map (double click)"
      onWider={zoom.zoomed ? () => zoom.zoomBy(1 / 1.5) : undefined}
      onNarrower={zoom.closest ? undefined : () => zoom.zoomBy(1.5)}
      onWhole={zoom.zoomed ? zoom.whole : undefined}
    />
  );
}

interface MapPanelProps {
  look: MapLook;
  // Its name over it, and what is said of it beside the name (none: no
  // room is kept for them, e.g. in a pane, whose head names it)
  title?: ReactNode;
  about?: ReactNode;
  // The values drawn (ny by nx; none yet: the note shows instead), the
  // range of the colours, and whether they diverge about its middle
  values: Float32Array | null;
  range: [number, number];
  diverging?: boolean;
  // The values read under the pointer and in the selection, if not those
  // drawn (e.g. a light drawn on a scale), and their unit
  read?: Float32Array;
  unit: string;
  // The range of the colour bar, if not that of the colours, and its scale
  // (of a light drawn on a scale)
  bar?: [number, number];
  scale?: Scale;
  // (the stretches of the colours are kept for each key, e.g. each map)
  stretchKey: string;
  // Whether the pixels are worth naming (not of a render, whose pixels
  // change with its size)
  pixels?: boolean;
  // The beam of the data, drawn in its corner
  beam?: Beam | null;
  // The length of an arcsec at the galaxy (kpc), said at its scale bar
  kpcPerArcsec?: number | null;
  // A pixel picked (marked), and what a click picks (none: nothing)
  mark?: [number, number];
  onPick?: (x: number, y: number) => void;
  // (the pixel under the pointer, as it moves)
  onHover?: (pixel: [number, number] | null) => void;
  kept?: [number | null, number | null] | null;
  out?: Uint8Array | null;
  // (another region, e.g. a crop, and how a drag of its corners changes it)
  outline?: Region | null;
  onOutline?: (region: Region) => void;
  // (the numbers of its pixels at its edges: where places are set by them)
  numbers?: boolean;
  contour?: string | null;
  // (drawn smoothly: a render, rather than pixels of data)
  smooth?: boolean;
  label: string;
  // What shows in place of the map while it has no values, and what is
  // drawn over it (of the size of the map on the screen, and the pixels
  // shown)
  note?: ReactNode;
  over?: (size: [number, number], shown: Region) => ReactNode;
}

export function MapPanel({
  look,
  title,
  about,
  values,
  range,
  diverging = false,
  read,
  unit,
  bar,
  scale,
  stretchKey,
  pixels = true,
  beam = null,
  kpcPerArcsec = null,
  mark,
  onPick,
  onHover,
  kept = null,
  out = null,
  outline = null,
  onOutline,
  numbers = false,
  contour = null,
  smooth = false,
  label,
  note,
  over,
}: MapPanelProps) {
  const { shape, frame, zoom, selection, select, selecting } = look;
  const nx = shape[1];
  const { shown } = zoom;
  // (a square, the same for every map, whatever its shape, and as it
  // zooms: see useZoom)
  const square = useSquare(UNDER + (title ? OVER : 0) + (numbers ? NUMBERS : 0));
  const [stretch, setStretch] = useStretches(stretchKey);
  const [hover, setHover] = useState<[number, number] | null>(null);
  const [saysSelection, toFront] = useSelectionPlace(selection !== null);
  const readValues = read ?? values;
  const hovered = (at: [number, number]) => {
    const value = readValues?.[at[1] * nx + at[0]];
    return value === undefined || !Number.isFinite(value)
      ? 'no value'
      : `${readable(value, 4)}${unit ? ` ${unit}` : ''}`;
  };
  return (
    <div className="map-panel" data-numbers={numbers || undefined} ref={square.stage}>
      {!values && note}
      {values && square.side !== undefined && (
        <figure className="map-figure" style={{ width: square.side }}>
          {title && (
            <PictureName
              title={title}
              about={
                numbers ? (
                  <>
                    {about}
                    {about && ', '}in pixels
                  </>
                ) : (
                  about
                )
              }
            />
          )}
          <div
            className="map-canvas"
            title={GESTURES}
            data-smooth={smooth || undefined}
            style={{ height: square.side }}
          >
            <MapView
              values={values}
              shape={shape}
              range={range}
              diverging={diverging}
              kept={kept}
              out={out}
              window={shown}
              mark={mark}
              region={selection}
              outline={outline}
              onOutline={onOutline}
              contour={contour}
              onPick={onPick}
              onRegion={selecting ? select : undefined}
              onZoom={zoom.zoomAt}
              onPan={zoom.panBy}
              onWhole={zoom.whole}
              onHover={(at) => {
                setHover(at);
                if (at) toFront();
                onHover?.(at);
              }}
              stretch={stretch}
              onStretch={setStretch}
              label={label}
            />
            {frame && (
              <SkyMarks
                frame={frame}
                across={shown[1] - shown[0] + 1}
                beam={beam}
                kpcPerArcsec={kpcPerArcsec}
              />
            )}
            {numbers && <PixelNumbers shown={shown} shape={shape} />}
            {over?.([square.side, square.side], shown)}
          </div>
          <ColourBar
            range={bar ?? range}
            scale={scale}
            diverging={diverging}
            unit={unit}
            stretch={stretch}
            onReset={() => setStretch(UNSTRETCHED)}
          />
        </figure>
      )}
      {values && selection !== null && saysSelection && (
        <InPlace name="selection">
          <span>{selectionText(selection, readValues, nx, unit, pixels ? null : frame)}</span>
          <IconButton label="Clear the selection (Esc)" onClick={() => select(null)}>
            <ClearIcon />
          </IconButton>
        </InPlace>
      )}
      {hover !== null && (
        <InPlace name="readout">
          {pixels && `Pixel ${hover[0]}, ${hover[1]} · `}
          {frame && `${skyText(hover, frame)} · `}
          {hovered(hover)}
        </InPlace>
      )}
    </div>
  );
}

// The numbers of the pixels of a map (of those shown) at its left and its
// bottom, each at the middle of its pixel
function PixelNumbers({
  shown: [x0, x1, y0, y1],
  shape: [ny, nx],
}: {
  shown: Region;
  shape: [number, number];
}) {
  const along = (first: number, last: number, size: number) =>
    ticks(Math.max(0, first), Math.min(size - 1, last), 5)
      .filter(Number.isInteger)
      .map((at) => ({ at, place: `${(100 * (at - first + 0.5)) / (last - first + 1)}%` }));
  return (
    <div className="map-numbers" aria-hidden="true">
      {along(x0, x1, nx).map(({ at, place }) => (
        <span key={`x${at}`} data-axis="x" style={{ left: place }}>
          {at}
        </span>
      ))}
      {along(y0, y1, ny).map(({ at, place }) => (
        <span key={`y${at}`} data-axis="y" style={{ bottom: place }}>
          {at}
        </span>
      ))}
    </div>
  );
}

// The name of a picture, over it from where it begins, and what is said of
// it
export function PictureName({
  title,
  about,
  children,
}: {
  title: ReactNode;
  about?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <figcaption className="picture-name">
      <b>{title}</b>
      {about && <span>{about}</span>}
      {children}
    </figcaption>
  );
}

// A pixel on the sky, in words: arcsec from the reference pixel
export function skyText(pixel: [number, number], frame: SkyFrame): string {
  return offsetText(skyOf(pixel, frame));
}

// An offset on the sky, in words: arcsec to the west and to the north
export function offsetText(offset: [number, number], digits = 3): string {
  return `(${offset.map((x) => `${signed(x, digits)}″`).join(', ')})`;
}

// (the selection: its size, in pixels, or else on the sky; and the
// statistics of the values in it)
function selectionText(
  box: Region,
  values: Float32Array | null | undefined,
  nx: number,
  unit: string,
  sky: SkyFrame | null,
): string {
  const [w, h] = [box[1] - box[0] + 1, box[3] - box[2] + 1];
  const size = sky
    ? `${significant(w * Math.abs(sky.step[0]), 3)}″ × ${significant(h * Math.abs(sky.step[1]), 3)}″`
    : `${w} × ${h} px`;
  return `${size}${values ? ` · ${statsText(regionStats(values, nx, box), unit, w * h)}` : ''}`;
}

function signed(value: number, digits = 3): string {
  const text = significant(Math.abs(value), digits);
  return value < -1e-9 ? `−${text}` : text;
}

// The side of the largest square in the space of a stage, less what is
// over and under it (undefined until the stage is measured)
function useSquare(room: number) {
  const stage = useRef<HTMLDivElement>(null);
  const [side, setSide] = useState<number>();
  useLayoutEffect(() => {
    const element = stage.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) =>
      setSide(
        Math.max(0, Math.floor(Math.min(entry.contentRect.width, entry.contentRect.height - room))),
      ),
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [room]);
  return { stage, side };
}

// How the colours of a map span its values: from the low to the high
// ones, or diverging about their median, about 0, or about a value (e.g.
// the systemic velocity of a galaxy)
export type Colours = 'sequential' | 'median' | 'zero' | number;

// The range of the colours of a map: from the 1st to the 99th percentile
// of its values; for one diverging, as wide on each side of its middle
export function robustRange(values: Float32Array, colours: Colours): [number, number] {
  const sorted = Array.from(values.filter(Number.isFinite)).sort((a, b) => a - b);
  if (sorted.length === 0) return [0, 1];
  const at = (q: number) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];
  const [low, high] = [at(0.01), at(0.99)];
  if (colours === 'sequential') return [low, high];
  const middle = colours === 'median' ? at(0.5) : colours === 'zero' ? 0 : colours;
  const half = Math.max(middle - low, high - middle) || 1;
  return [middle - half, middle + half];
}

// A range of velocities, of at least 1 km/s on each side of its middle: of
// values all but equal, what little they differ by would take all the
// colours
export function velocityRange([low, high]: [number, number]): [number, number] {
  const middle = (low + high) / 2;
  const half = Math.max(high - middle, 1);
  return [middle - half, middle + half];
}
