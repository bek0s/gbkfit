// What a lens makes of a source behind it (see the server's LensViewInfo):
// the image plane, as the images of a round test source (each point shot
// back to the source plane through the deflection of the lens: beta =
// theta - alpha), or as the convergence or the magnification of the lens
// (of the Jacobian of its deflection, by finite differences), with its
// critical curves and the handles of the piece selected (dragged, they set
// its parameters); and at its side (under it, in a narrow picture) the
// source plane, with its caustics and the test source, which a drag moves,
// and the numbers of the source (not saved). The planes (north up, east
// left; +x is west) are in the colour map of the maps; their field is that
// of the view (see LensFrame), which the bar zooms by round steps or fits
// to the lens again.
import { useElementSize } from '@mantine/hooks';
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent,
  type ReactNode,
} from 'react';
import type { LensFrame, LensView } from '../../api/queries';
import { ColourBar, type Scale } from '../../components/ColourBar';
import {
  rampColour,
  rampStops,
  signedLog,
  useColourMap,
  useScheme,
} from '../../components/colours';
import { KeyLine } from '../../components/CurvePlot';
import { fmt, readable, significant, ticks } from '../../components/format';
import { PictureName } from '../../components/MapPanel';
import { placeIn, valueIn } from '../../components/ParamRow';
import { barLength, Compass, ScaleBar } from '../../components/SkyMarks';
import { Check } from '../../components/ui/inputs';
import { InPlace } from '../../components/ui/places';
import { NumberInput, Row, Track } from '../../components/ui/rows';
import {
  BeforeError,
  FieldTool,
  Picture,
  ToolBar,
  type ViewItem,
  ViewTabs,
} from '../../components/ui/views';
import { snap } from '../../components/values';
import type { Dots, Handles } from './LensScreen';

// A round test source: its centre and its dispersion (arcsec)
export interface Source {
  x: number;
  y: number;
  size: number;
}

type Mode = 'images' | 'kappa' | 'mu';

const MODES: ViewItem<Mode>[] = [
  { value: 'images', label: 'Images' },
  { value: 'kappa', label: 'Convergence κ' },
  { value: 'mu', label: 'Magnification μ' },
];

// The values that the colours of the image plane run over: the light of the
// images (that of the centre of the source: 1), the convergence, and the
// magnification, with its sign (negative where the image is mirrored)
const COLOURS: Record<Mode, { range: [number, number]; scale: Scale; diverging: boolean }> = {
  images: { range: [0, 1], scale: 'linear', diverging: false },
  kappa: { range: [0, 2], scale: 'linear', diverging: false },
  mu: { range: [-100, 100], scale: 'signedLog', diverging: true },
};

// The colours of the curves (tokens)
const CRITICAL = 'cat1';
const CAUSTIC = 'cat2';

// The pixels across a plane
const PIXELS = 300;

// The largest test source, in half-widths of the field
const LARGEST_SOURCE = 0.13;

// What the picture says of what it shows, if not the lens as it is (e.g.
// the last picture, of a lens with a problem); bad, if it is a problem
export type PictureNote = { text: string; bad: boolean };

// A view of no lens (no piece shown): the source as it is, over a field
// (by default, 4 arcsec about the origin)
export function bareView(frame: LensFrame | null): LensView {
  const { half, centre } = frame ?? { half: 2, centre: [0, 0] as [number, number] };
  return {
    half,
    centre,
    source_redshift: null,
    size: 2,
    alpha_x: [0, 0, 0, 0],
    alpha_y: [0, 0, 0, 0],
    critical: [],
    caustics: [],
    left_out: [],
  };
}

export function LensPicture({
  view,
  note,
  onZoom,
  onFit,
  source,
  onSource,
  selected,
  handles,
  dots,
  onPick,
  onClearPick,
  onHandle,
}: {
  // What it draws (none: none yet), and what it says of it
  view: LensView | undefined;
  note: PictureNote | null;
  // What the zoom does and what fits the field to the lens again
  onZoom: (wider: boolean) => void;
  onFit: () => void;
  source: Source;
  onSource: (source: Source) => void;
  // The piece selected, and its handles
  selected: string | null;
  handles: Handles;
  // The centres of the other pieces, and what a click on one does; what
  // Esc does (the piece no longer selected)
  dots: Dots;
  onPick: (piece: string) => void;
  onClearPick: () => void;
  onHandle: (name: string, value: number) => void;
}) {
  const [mode, setMode] = useState<Mode>('images');
  const [curves, setCurves] = useState(true);
  const [showHandles, setShowHandles] = useState(true);
  useEffect(() => {
    const key = (event: KeyboardEvent) =>
      event.key === 'Escape' && !(event.target instanceof HTMLInputElement) && onClearPick();
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, [onClearPick]);
  const shown = showHandles ? handles : null;
  return (
    <Picture label="The picture of the lens" className="ln" isStale={note?.bad}>
      <ViewTabs label="What the image plane shows" items={MODES} value={mode} onChange={setMode} />
      <ToolBar
        end={
          <FieldTool
            text={view ? `${significant(2 * view.half, 3)}″` : ''}
            whole="Fit the field to the lens"
            onWider={view && (() => onZoom(true))}
            onNarrower={view && (() => onZoom(false))}
            onWhole={view && onFit}
          />
        }
      >
        <Check
          checked={curves}
          onChange={setCurves}
          label="Curves"
          title="The critical curves and the caustics"
        />
        <Check
          checked={showHandles}
          onChange={setShowHandles}
          label="Handles"
          title="The handles of the piece selected, and the centres of the others"
        />
      </ToolBar>
      {view ? (
        <div className="picture-body ln-planes">
          <figure className="ln-image">
            <PictureName title="Image plane">
              {note ? (
                <span className="ln-key">
                  {note.bad ? (
                    <BeforeError why={note.text} />
                  ) : (
                    <span title={note.text}>{note.text}</span>
                  )}
                </span>
              ) : (
                <span className="ln-key">
                  {curves && view.critical.length > 0 && (
                    <CurveKey colour={CRITICAL}>critical curves</CurveKey>
                  )}
                  {shown?.kind === 'shape' && shown.keys.posa && (
                    <CurveKey colour="fg" dash="4 3">
                      {shown.keys.theta_e ? 'mass contour' : 'shape'}{' '}
                      <span className="ln-key-of">of {selected}</span>
                    </CurveKey>
                  )}
                </span>
              )}
            </PictureName>
            <ImagePlane
              view={view}
              source={source}
              mode={mode}
              curves={curves}
              handles={shown}
              dots={showHandles ? dots : []}
              onPick={onPick}
              onHandle={onHandle}
            />
            <ColourBar {...COLOURS[mode]} unit="" />
          </figure>
          <div className="ln-side">
            <figure>
              <PictureName title="Source plane">
                <span className="ln-key">
                  {curves && view.caustics.length > 0 && (
                    <CurveKey colour={CAUSTIC}>caustics</CurveKey>
                  )}
                </span>
              </PictureName>
              <SourcePlane view={view} source={source} curves={curves} onSource={onSource} />
            </figure>
            <TestSource view={view} source={source} onSource={onSource} />
          </div>
        </div>
      ) : (
        <div className="picture-body">
          {note ? <p className="ln-none">{note.text}</p> : <div className="gx-map-wait" />}
        </div>
      )}
    </Picture>
  );
}

// A curve of a plane, in the line of its name
function CurveKey({
  colour,
  dash,
  children,
}: {
  colour: string;
  dash?: string;
  children: ReactNode;
}) {
  return (
    <span>
      <KeyLine colour={colour} dash={dash} />
      {children}
    </span>
  );
}

// --- The lens, on the grid of its deflection ---------------------------

// Where the light seen at a point of the image plane comes from, on the
// source plane
function raysOf(view: LensView): (x: number, y: number) => [number, number] {
  const at = gridOf(view);
  return (x, y) => {
    const [gx, gy] = at(x, y);
    return [
      x - bilinear(view.alpha_x, view.size, gx, gy),
      y - bilinear(view.alpha_y, view.size, gx, gy),
    ];
  };
}

// The place of a point on the grid of a view, in its steps
function gridOf({
  half,
  centre: [cx, cy],
  size,
}: LensView): (x: number, y: number) => [number, number] {
  const perArcsec = (size - 1) / (2 * half);
  return (x, y) => [(x - cx + half) * perArcsec, (y - cy + half) * perArcsec];
}

// The light of a source at a point of its plane (at its centre: 1)
const lightOf = (source: Source, x: number, y: number) =>
  Math.exp(-((x - source.x) ** 2 + (y - source.y) ** 2) / (2 * source.size ** 2));

// The fields of the deflection on its grid, for the maps of the lens: its
// convergence (half the divergence) and the determinant of the Jacobian of
// the lens mapping (1 / magnification), by finite differences
function lensFields(view: LensView) {
  const n = view.size;
  const step = (2 * view.half) / (n - 1);
  const ax = view.alpha_x;
  const ay = view.alpha_y;
  const kappa = new Float64Array(n * n);
  const det = new Float64Array(n * n);
  const d = (values: number[], i: number, j: number, along: 'x' | 'y') => {
    if (along === 'x') {
      const a = Math.max(0, i - 1),
        b = Math.min(n - 1, i + 1);
      return (values[j * n + b] - values[j * n + a]) / ((b - a) * step);
    }
    const a = Math.max(0, j - 1),
      b = Math.min(n - 1, j + 1);
    return (values[b * n + i] - values[a * n + i]) / ((b - a) * step);
  };
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const xx = d(ax, i, j, 'x'),
        yy = d(ay, i, j, 'y'),
        xy = d(ax, i, j, 'y'),
        yx = d(ay, i, j, 'x');
      kappa[j * n + i] = 0.5 * (xx + yy);
      det[j * n + i] = (1 - xx) * (1 - yy) - xy * yx;
    }
  }
  return { kappa, det };
}

// How many times the lens magnifies a source: the light of its images in
// the field over its own, on points close enough for its size
function magnificationOf(view: LensView, source: Source): number {
  const n = Math.min(900, Math.max(PIXELS, Math.ceil((6 * view.half) / source.size)));
  const step = (2 * view.half) / n;
  const [x0, y0] = [view.centre[0] - view.half + step / 2, view.centre[1] - view.half + step / 2];
  const rays = raysOf(view);
  let sum = 0;
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) sum += lightOf(source, ...rays(x0 + i * step, y0 + j * step));
  return (sum * step ** 2) / (2 * Math.PI * source.size ** 2);
}

// A map (n by n, row-major, the first row at the lowest y) between its
// points
function bilinear(values: ArrayLike<number>, n: number, gx: number, gy: number): number {
  const x0 = Math.max(0, Math.min(n - 2, Math.floor(gx)));
  const y0 = Math.max(0, Math.min(n - 2, Math.floor(gy)));
  const fx = Math.min(1, Math.max(0, gx - x0));
  const fy = Math.min(1, Math.max(0, gy - y0));
  const at = (x: number, y: number) => values[y * n + x];
  return (
    (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) +
    (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy
  );
}

// --- A plane -------------------------------------------------------------

// Where things are on a plane as it is drawn (px, from its top left corner),
// and the point under the pointer (arcsec)
interface Place {
  width: number;
  x: (x: number) => number;
  y: (y: number) => number;
  length: (arcsec: number) => number;
  pointer: (event: { clientX: number; clientY: number }) => [number, number];
}

// The room of a number along the edges of a plane (px), and how far one is
// from their ends, at the least
const ROOM = 70;
const END = 12;

// A plane of a field: a map (at a point, the fraction of the ramp of its
// colour), what is drawn over it, the marks of the sky, and the positions
// along its left and lower edges; the point under the pointer reads in the
// bar at the foot, with what the map has there (read)
function Plane({
  view,
  half,
  map,
  diverging = false,
  read,
  label,
  title,
  onDrag,
  children,
}: {
  view: LensView;
  half: number;
  // (where on the ramp of its colours a point is, 0 to 1)
  map: (x: number, y: number) => number;
  diverging?: boolean;
  read?: (x: number, y: number) => string;
  label: string;
  title?: string;
  // (a press, and the drag from it, anywhere on it)
  onDrag?: (point: [number, number]) => void;
  children: (place: Place) => ReactNode;
}) {
  const [cx, cy] = view.centre;
  const { ref, width } = useElementSize();
  const canvas = useRef<HTMLCanvasElement>(null);
  const [pointer, setPointer] = useState<[number, number] | null>(null);
  // (in the colours of the theme and scheme of the page, and the colour map
  // chosen, as they change)
  const scheme = useScheme();
  const chosen = useColourMap();
  useEffect(() => {
    const context = canvas.current?.getContext('2d');
    if (!context) return;
    const stops = rampStops(diverging);
    const colours = Array.from({ length: 256 }, (_, i) => rampColour(stops, i / 255));
    const image = context.createImageData(PIXELS, PIXELS);
    const step = (2 * half) / PIXELS;
    for (let j = 0; j < PIXELS; j++) {
      for (let i = 0; i < PIXELS; i++) {
        const at = map(cx - half + (i + 0.5) * step, cy + half - (j + 0.5) * step);
        const [r, g, b] = colours[Math.round(255 * Math.max(0, Math.min(1, at)))];
        image.data.set([r, g, b, 255], (j * PIXELS + i) * 4);
      }
    }
    context.putImageData(image, 0, 0);
  }, [map, diverging, half, cx, cy, scheme, chosen]);
  const place: Place = {
    width,
    x: (x) => ((x - cx + half) / (2 * half)) * width,
    y: (y) => ((cy + half - y) / (2 * half)) * width,
    length: (arcsec) => (arcsec / (2 * half)) * width,
    pointer: ({ clientX, clientY }) => {
      const box = canvas.current!.getBoundingClientRect();
      return [
        cx - half + ((clientX - box.left) / box.width) * 2 * half,
        cy + half - ((clientY - box.top) / box.height) * 2 * half,
      ];
    },
  };
  const numbers = (centre: number, at: (value: number) => number) =>
    ticks(centre - half, centre + half, Math.max(2, Math.floor(width / ROOM))).filter(
      (value) => at(value) > END && at(value) < width - END,
    );
  return (
    <div
      className="ln-plane"
      ref={ref}
      title={title}
      data-drags={onDrag !== undefined || undefined}
      onPointerDown={
        onDrag &&
        ((event) => {
          event.preventDefault();
          event.currentTarget.setPointerCapture(event.pointerId);
          onDrag(place.pointer(event));
        })
      }
      onPointerMove={(event) => {
        setPointer(place.pointer(event));
        if (event.buttons & 1) onDrag?.(place.pointer(event));
      }}
      onPointerLeave={() => setPointer(null)}
    >
      <canvas ref={canvas} width={PIXELS} height={PIXELS} aria-label={label} />
      {width > 0 && (
        <>
          {numbers(cx, place.x).map((x) => (
            <span key={x} className="ln-number" data-axis="x" style={{ left: place.x(x) }}>
              {readable(x, 3)}″
            </span>
          ))}
          {numbers(cy, place.y).map((y) => (
            <span key={y} className="ln-number" data-axis="y" style={{ top: place.y(y) }}>
              {readable(y, 3)}″
            </span>
          ))}
          <svg className="ln-over" width={width} height={width}>
            {children(place)}
          </svg>
        </>
      )}
      <ScaleBar length={barLength(view.half)} half={half} />
      <Compass />
      {pointer && (
        <InPlace name="readout">
          ({fmt(pointer[0])}″, {fmt(pointer[1])}″){read && ` · ${read(...pointer)}`}
        </InPlace>
      )}
    </div>
  );
}

// Curves of a view, as a path on a plane
function curvePath(lines: number[][][], place: Place): string {
  return lines
    .map(
      (line) =>
        `M${line.map(([x, y]) => `${place.x(x).toFixed(1)},${place.y(y).toFixed(1)}`).join('L')}`,
    )
    .join('');
}

function ImagePlane({
  view,
  source,
  mode,
  curves,
  handles,
  dots,
  onPick,
  onHandle,
}: {
  view: LensView;
  source: Source;
  mode: Mode;
  curves: boolean;
  handles: Handles;
  dots: Dots;
  onPick: (piece: string) => void;
  onHandle: (name: string, value: number) => void;
}) {
  const fields = useMemo(() => lensFields(view), [view]);
  // (what the map has at a point: its light, its convergence, or its
  // magnification)
  const valueAt = useCallback(
    (x: number, y: number) => {
      if (mode === 'images') return lightOf(source, ...raysOf(view)(x, y));
      const [gx, gy] = gridOf(view)(x, y);
      return mode === 'kappa'
        ? bilinear(fields.kappa, view.size, gx, gy)
        : 1 / bilinear(fields.det, view.size, gx, gy);
    },
    [view, fields, mode, source],
  );
  const map = useCallback(
    (x: number, y: number) => {
      const on = mode === 'mu' ? signedLog : (value: number) => value;
      const [low, high] = COLOURS[mode].range.map(on);
      return (on(valueAt(x, y)) - low) / (high - low);
    },
    [valueAt, mode],
  );
  // (the light to a thousandth of that of the centre of the source)
  const read = (x: number, y: number) =>
    mode === 'images'
      ? `light ${Number(valueAt(x, y).toFixed(3))}`
      : `${mode === 'mu' ? 'μ' : 'κ'} ${readable(valueAt(x, y), 3)}`;
  return (
    <Plane
      view={view}
      half={view.half}
      map={map}
      diverging={COLOURS[mode].diverging}
      read={read}
      label="What the lens makes of the source"
    >
      {(place) => (
        <>
          {curves && (
            <path
              className="ln-curve"
              d={curvePath(view.critical, place)}
              style={{ stroke: `var(--${CRITICAL})` }}
            />
          )}
          {dots.map((dot) => (
            <circle
              key={dot.piece}
              className="ln-dot"
              cx={place.x(dot.x)}
              cy={place.y(dot.y)}
              r={6}
              style={{ fill: dot.colour }}
              onClick={() => onPick(dot.piece)}
            >
              <title>Select {dot.piece}</title>
            </circle>
          ))}
          {handles && (
            <HandleShapes handles={handles} half={view.half} place={place} onHandle={onHandle} />
          )}
        </>
      )}
    </Plane>
  );
}

function SourcePlane({
  view,
  source,
  curves,
  onSource,
}: {
  view: LensView;
  source: Source;
  curves: boolean;
  onSource: (source: Source) => void;
}) {
  const half = view.half / 2;
  const map = useCallback((x: number, y: number) => lightOf(source, x, y), [source]);
  const rounded = (value: number) => snap(value, [0, 2 * half]);
  return (
    <Plane
      view={view}
      half={half}
      map={map}
      label="The source"
      title="Drag to move the test source"
      onDrag={([x, y]) => onSource({ ...source, x: rounded(x), y: rounded(y) })}
    >
      {(place) => (
        <>
          {curves && (
            <path
              className="ln-curve"
              d={curvePath(view.caustics, place)}
              style={{ stroke: `var(--${CAUSTIC})` }}
            />
          )}
          <circle className="ln-knob" cx={place.x(source.x)} cy={place.y(source.y)} r={6} />
        </>
      )}
    </Plane>
  );
}

// The numbers of the test source, and how many times it is magnified
function TestSource({
  view,
  source,
  onSource,
}: {
  view: LensView;
  source: Source;
  onSource: (source: Source) => void;
}) {
  const magnification = useMemo(() => magnificationOf(view, source), [view, source]);
  const times = readable(magnification, 3);
  const magnified = times === '1' ? 'not magnified' : `magnified ${times} times`;
  const [cx, cy] = view.centre;
  const largest = LARGEST_SOURCE * view.half;
  const rows: {
    key: keyof Source;
    title: string;
    span: [number, number];
    valid?: (value: number) => boolean;
    allowed?: string;
  }[] = [
    {
      key: 'size',
      title: 'Size σ',
      span: [largest / 50, largest],
      valid: (v) => Number.isFinite(v) && v > 0,
      allowed: 'above 0',
    },
    { key: 'x', title: 'Position (x)', span: [cx - view.half / 2, cx + view.half / 2] },
    { key: 'y', title: 'Position (y)', span: [cy - view.half / 2, cy + view.half / 2] },
  ];
  return (
    <section className="ln-source" aria-label="The test source">
      <PictureName
        title="Test source"
        about={<span title="The light of its images in the field over its own">{magnified}</span>}
      />
      {rows.map(({ key, title, span, valid, allowed }) => (
        <Row
          key={key}
          title={title}
          unit="″"
          box={
            <NumberInput
              value={source[key]}
              label={`The test source: ${title}`}
              valid={valid}
              allowed={allowed}
              onChange={(value) => onSource({ ...source, [key]: value })}
            />
          }
          beside={
            <Track
              at={placeIn(span, source[key])}
              label={`The test source: ${title}`}
              onAt={(at) => onSource({ ...source, [key]: valueIn(span, at) })}
            />
          }
        />
      ))}
    </section>
  );
}

// --- The handles -----------------------------------------------------------

// The room that the words of a handle need on either side of it (px)
const WORDS = 66;

// The handles of a piece (see handlesOf): a drag of one sets the
// parameters it shows, to the values under the pointer (which the screen
// settles and rounds as their rows do)
function HandleShapes({
  handles,
  half,
  place,
  onHandle,
}: {
  handles: NonNullable<Handles>;
  half: number;
  place: Place;
  onHandle: (name: string, value: number) => void;
}) {
  const { keys, values } = handles;
  const v = (key: keyof typeof keys, fallback = 0) => (keys[key] ? values[keys[key]!] : fallback);
  const angle = (dx: number, dy: number) =>
    ((((Math.atan2(-dx, dy) * 180) / Math.PI) % 180) + 180) % 180;
  const knob = (x: number, y: number, onMove: (x: number, y: number) => void, r = 7) => (
    <circle
      className="ln-knob"
      cx={place.x(x)}
      cy={place.y(y)}
      r={r}
      onPointerDown={(event: PointerEvent<SVGCircleElement>) => {
        // (no text selected by the drag, which would cancel it; see Track)
        event.preventDefault();
        event.stopPropagation();
        event.currentTarget.setPointerCapture(event.pointerId);
      }}
      onPointerMove={(event) =>
        event.buttons & 1 &&
        event.currentTarget.hasPointerCapture(event.pointerId) &&
        onMove(...place.pointer(event))
      }
    />
  );
  const line = (x1: number, y1: number, x2: number, y2: number) => (
    <line className="ln-line" x1={place.x(x1)} y1={place.y(y1)} x2={place.x(x2)} y2={place.y(y2)} />
  );
  // (inside the plane, wherever its handle is)
  const words = (x: number, y: number, below: number, text: ReactNode) => (
    <text
      className="ln-words"
      x={Math.max(WORDS, Math.min(place.width - WORDS, place.x(x)))}
      y={Math.max(16, Math.min(place.width - 8, place.y(y) + below))}
      textAnchor="middle"
    >
      {text}
    </text>
  );
  const posa = v('posa');
  const ux = -Math.sin((posa * Math.PI) / 180);
  const uy = Math.cos((posa * Math.PI) / 180);
  if (handles.kind === 'shear') {
    const length = v('gamma') * half * 8;
    return (
      <g>
        {line(-length * ux, -length * uy, length * ux, length * uy)}
        {knob(length * ux, length * uy, (x, y) => {
          onHandle(keys.posa!, angle(x, y));
          onHandle(keys.gamma!, Math.hypot(x, y) / (half * 8));
        })}
        {words(length * ux, length * uy, -14, `γ ${fmt(v('gamma'))} · ${readable(posa, 3)}°`)}
      </g>
    );
  }
  const cx = v('xpos');
  const cy = v('ypos');
  const q = keys.q ? Math.max(0.001, v('q')) : 1;
  const size = keys.theta_e ? v('theta_e') : half / 4;
  const a = size / Math.sqrt(q);
  const b = size * Math.sqrt(q);
  return (
    <g>
      {keys.posa && (
        <>
          <ellipse
            className="ln-line"
            strokeDasharray="5 4"
            cx={place.x(cx)}
            cy={place.y(cy)}
            rx={place.length(a)}
            ry={place.length(b)}
            transform={`rotate(${-(90 + posa)} ${place.x(cx)} ${place.y(cy)})`}
          />
          {line(cx, cy, cx + a * ux, cy + a * uy)}
          {knob(cx + a * ux, cy + a * uy, (x, y) => {
            onHandle(keys.posa!, angle(x - cx, y - cy));
            if (keys.theta_e) onHandle(keys.theta_e, Math.hypot(x - cx, y - cy) * Math.sqrt(q));
          })}
          {keys.q &&
            knob(
              cx + b * uy,
              cy - b * ux,
              (x, y) => {
                const along = Math.abs((x - cx) * uy - (y - cy) * ux);
                onHandle(keys.q!, (along / size) ** 2);
              },
              6,
            )}
          {words(
            cx,
            cy,
            24,
            <>
              {keys.theta_e && (
                <>
                  θ
                  <tspan dy={3} fontSize="0.75em">
                    E
                  </tspan>
                  <tspan dy={-3}> {fmt(size)}″ · </tspan>
                </>
              )}
              {readable(posa, 3)}°{keys.q && ` · q ${fmt(q)}`}
            </>,
          )}
        </>
      )}
      {knob(cx, cy, (x, y) => {
        onHandle(keys.xpos!, x);
        onHandle(keys.ypos!, y);
      })}
    </g>
  );
}
