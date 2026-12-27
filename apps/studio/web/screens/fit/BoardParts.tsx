// The parts of the board of a fit (see Board) that its views share: the
// scale of its residuals, the sizes of its maps, what a view is given and
// what it marks (pins, cuts), a map of the board (with the cursor of its
// view, its marks of the sky, and a cut with ends to drag), its axes, the
// labels of its rows, its bar, its readout, and how it writes numbers.
import { useMemo, useState, type CSSProperties, type ReactNode } from 'react';
import type { SetupObserved } from '../../api/queries';
import { rampGradient, useScheme } from '../../components/colours';
import { significant, ticks } from '../../components/format';
import { robustRange, type Colours } from '../../components/MapPanel';
import { MapView } from '../../components/MapView';
import { frameOf, pixelRatio, type SkyFrame } from '../../components/sky';
import { barLength } from '../../components/SkyMarks';
import { psfEllipse, type Ellipse } from '../observation/model';

// The residuals over the noise: the colours span this many σ about 0
export const RESIDUAL_SIGMAS = 5;

// The sizes of the maps of the board (px; of a channel, the other views
// scale it)
export type Size = 's' | 'm' | 'l';

export const CELL: Record<Size, number> = { s: 92, m: 120, l: 160 };

// The width and the height (px) of a map of nx by ny pixels of a frame,
// in its shape on the sky: as large as a square of a side, but no wider
export function mapSize(side: number, [nx, ny]: number[], frame: SkyFrame | null): [number, number] {
  const shape = (ny * pixelRatio(frame)) / nx;
  const width = side / Math.sqrt(Math.max(1, shape));
  return [Math.round(width), Math.round(width * shape)];
}

// An array of an observation observed (see the server's ObservedArrayInfo)
export type ObservedArray = SetupObserved['arrays'][number];

// The arrays of a data item of an observation: its model, and with data,
// the data, their errors (if given), and the residuals: over the noise,
// and the data minus the model (in the unit of the data)
export interface ItemArrays {
  item: string;
  model: ObservedArray;
  data?: ObservedArray;
  error?: ObservedArray;
  residual?: ObservedArray;
  difference?: ObservedArray;
}

// How the residuals are shown: over the noise (in σ, on one scale), or the
// data minus the model (in the unit of the data, about 0 on half the range
// of the data)
export type ResidualMode = 'sigma' | 'difference';

// A pixel of a map (x, y; y up), and a cut across one: its two ends
export type Pixel = [number, number];
export type Line = [Pixel, Pixel];

// What the views of an observation mark: the pixels whose spectra are
// pinned, the cut of PV (along the major and minor axes, or drawn, with
// its ends), the cut across moment maps (none: along the major axis), and
// the line the moments of a cube are about (none: the first)
export interface Marks {
  pins: Pixel[];
  cut: 'axes' | 'drawn';
  drawn: Line | null;
  across: Line | null;
  line: string | null;
  // The channels shown: the first (null: none chosen), and every how many
  first: number | null;
  every: 1 | 3 | 5;
}

export const NO_MARKS: Marks = { pins: [], cut: 'axes', drawn: null, across: null, line: null, first: null, every: 3 };

// A model on the board: its key, its name (of its rows), its colour (CSS;
// none: the colour of the model of the board), the reduced χ² of its data
// of the observation, its evaluation (the observation observed), and the
// arrays of its items; and whether it is a part of the first model alone
// (e.g. a component of its galaxy): beside the data, without residuals
export interface BoardModel {
  key: string;
  name: string;
  colour: string | null;
  chi2: number | null;
  observed: SetupObserved;
  items: ItemArrays[];
  part?: boolean;
}

// The model that a view is about (its axes, its systemic velocity): the
// part shown alone, if any, else the first
export function subjectOf(models: BoardModel[]): BoardModel {
  return models.find((model) => model.part) ?? models[0];
}

// What a view of the board is given: its models (the first gives the data,
// the same for all, and where they are), the name of the row of the data,
// what the board shows (the size of its maps, whether the residuals and
// how, and whether each map has colours of its own), whether the cursor is
// on every map of the view, what chooses the view (at the start of its
// bar), and its marks, and how they change
export interface ViewProps {
  models: BoardModel[];
  data: string;
  size: Size;
  residuals: boolean;
  mode: ResidualMode;
  own: boolean;
  linked: boolean;
  switcher: ReactNode;
  marks: Marks;
  onMarks: (change: (marks: Marks) => Marks) => void;
}

// The residuals of an item shown so (none without data)
export function residualOf(item: ItemArrays, mode: ResidualMode): ObservedArray | undefined {
  return mode === 'sigma' ? item.residual : item.difference;
}

// The range of the colours of the residuals shown so: over the noise, the
// scale of the board; the data minus the model, half the range of the
// colours of the data, about 0
export function residualRange(mode: ResidualMode, data: [number, number]): [number, number] {
  if (mode === 'sigma') return [-RESIDUAL_SIGMAS, RESIDUAL_SIGMAS];
  const half = (data[1] - data[0]) / 2 || 1;
  return [-half, half];
}

// The bar of a view: what chooses the view, its options, and at its end,
// if shown, the scale of the residuals (once for the whole board)
export function ViewBar({ switcher, legend, children }: { switcher: ReactNode; legend: ResidualMode | null; children?: ReactNode }) {
  return (
    <div className="fx-bd-bar">
      {switcher}
      {children}
      {legend && <ResidualLegend mode={legend} />}
    </div>
  );
}

function ResidualLegend({ mode }: { mode: ResidualMode }) {
  useScheme();
  const sigma = mode === 'sigma';
  return (
    <span className="fx-bd-legend" title={sigma ? 'The data minus the model, over the noise the fit counts' : 'The data minus the model, in the unit of the data'}>
      residuals <span>{sigma ? `−${RESIDUAL_SIGMAS}σ` : '−'}</span>
      <i style={{ background: rampGradient(true, 'to right') }} />
      <span>{sigma ? `+${RESIDUAL_SIGMAS}σ` : '+'}</span>
      {!sigma && <span>half the data's range, about 0</span>}
    </span>
  );
}

// The pixel under the cursor of a view: of a group of maps of one grid
// (e.g. the channels of a cube, or a cut through it), on one of them
export interface Cursor {
  group: string;
  cell: string;
  x: number;
  y: number;
}

// The frame of the pixels of an array of an observation on the sky (none:
// not known)
export function frameIn(observed: SetupObserved, array: ObservedArray | undefined): SkyFrame | null {
  return frameOf(array?.step, array?.rpix, observed.rota);
}

// Where the maps of an observation are on the sky, for their marks: the
// frame of their pixels, and the PSF (none without one)
export interface OnSky {
  frame: SkyFrame;
  psf: Ellipse | null;
}

// Where the maps of an array of an observation are (none: not known)
export function onSky(observed: SetupObserved, array: ObservedArray): OnSky | null {
  const frame = frameIn(observed, array);
  return frame && { frame, psf: psfEllipse(observed.psf) };
}

// The marks of a map of the sky of a size (px), nx pixels across: north
// and east in its upper right corner, the PSF at its half maximum in its
// lower left one, and a scale bar in its lower right one, off its foot by
// so many px
function MapMarks({ sky: { frame, psf }, nx, width, height, lift }: { sky: OnSky; nx: number; width: number; height: number; lift: number }) {
  // (px to the arcsec)
  const scale = width / (nx * Math.abs(frame.step[0]));
  const bar = barLength(width / scale / 2);
  const foot = height - 7 - lift;
  // (a length along a position angle, down the page from the corner)
  const along = (pa: number, length: number) => {
    const angle = ((pa - frame.rota) * Math.PI) / 180;
    return [-Math.sin(angle) * length, -Math.cos(angle) * length];
  };
  const letters = [
    { text: 'N', at: along(0, 21) },
    { text: 'E', at: along(90, 21) },
  ];
  const corner = [width - 9 - Math.max(0, ...letters.map(({ at }) => at[0])), 9 - Math.min(0, ...letters.map(({ at }) => at[1]))];
  const [north, east] = [along(0, 13), along(90, 13)].map(([x, y]) => `${corner[0] + x} ${corner[1] + y}`);
  const [major, minor] = psf ? [psf.major * scale, psf.minor * scale] : [0, 0];
  const beam = [6 + major / 2, foot - major / 2];
  const lines = (
    <>
      <path d={`M${north}L${corner.join(' ')}L${east}`} />
      <path d={`M${width - 7 - bar * scale} ${foot}H${width - 7}`} />
      {psf && <ellipse cx={beam[0]} cy={beam[1]} rx={minor / 2} ry={major / 2} transform={`rotate(${frame.rota - psf.angle} ${beam.join(' ')})`} />}
    </>
  );
  return (
    <svg className="fx-bd-over fx-bd-marks" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`North, east, ${psf ? 'the PSF, ' : ''}and a bar of ${significant(bar, 3)}″`}>
      <g className="fx-bd-marks-halo">{lines}</g>
      {lines}
      {letters.map(({ text, at }) => (
        <text key={text} x={corner[0] + at[0]} y={corner[1] + at[1] + 3.5} textAnchor="middle">
          {text}
        </text>
      ))}
      <text x={width - 7} y={foot - 5} textAnchor="end">
        {significant(bar, 3)}″
      </text>
    </svg>
  );
}

// The room the caption of a map takes at its foot (px)
const CAPTION = 18;

// A map of the board: its values (ny by nx; none yet: a wait) in a box of
// a size, coloured over a range (or, if given how, its own, which its
// caption says; diverging about its middle; grey under contours), with
// lines over it (in its pixels, x to the right and y down from its top
// row, as of contourPath), what goes over it (e.g. the ends of a cut), its
// marks, if given where it is on the sky (the first map of a view), and
// the cursor of its view, which it moves (the cursor of another map of its
// group, if linked); a click picks a pixel, if asked
export function Cell({
  id,
  group,
  values,
  shape,
  range,
  own,
  diverging = false,
  grey = false,
  width,
  height,
  lines,
  sky,
  cursor,
  linked,
  onCursor,
  onPick,
  label,
  children,
}: {
  id: string;
  group: string;
  values: Float32Array | undefined;
  shape: [number, number];
  range: [number, number];
  own?: Colours;
  diverging?: boolean;
  grey?: boolean;
  width: number;
  height: number;
  lines?: ReactNode;
  sky?: OnSky | null;
  cursor: Cursor | null;
  linked: boolean;
  onCursor: (cursor: Cursor | null) => void;
  onPick?: (x: number, y: number) => void;
  label: string;
  children?: ReactNode;
}) {
  const [ny, nx] = shape;
  const shows = cursor !== null && cursor.group === group && (linked || cursor.cell === id) && cursor.x < nx && cursor.y < ny;
  const ownRange = useMemo(() => (own && values ? robustRange(values, own) : null), [own, values]);
  return (
    <div className="fx-bd-cell" style={{ width, height }} data-grey={grey || undefined}>
      {values && values.length === nx * ny ? (
        <MapView
          values={values}
          shape={shape}
          range={ownRange ?? range}
          diverging={diverging}
          label={label}
          onPick={onPick}
          onHover={(pixel) => onCursor(pixel && { group, cell: id, x: pixel[0], y: pixel[1] })}
        />
      ) : (
        <div className="gx-map-wait" />
      )}
      <svg className="fx-bd-over" viewBox={`0 0 ${nx} ${ny}`} preserveAspectRatio="none" aria-hidden="true">
        {lines}
        {shows && (
          <g className="fx-bd-cross">
            <line x1={0} x2={nx} y1={ny - cursor.y - 0.5} y2={ny - cursor.y - 0.5} />
            <line x1={cursor.x + 0.5} x2={cursor.x + 0.5} y1={0} y2={ny} />
            <rect x={cursor.x} y={ny - 1 - cursor.y} width={1} height={1} />
          </g>
        )}
      </svg>
      {sky && <MapMarks sky={sky} nx={nx} width={width} height={height} lift={ownRange ? CAPTION : 0} />}
      {children}
      {ownRange && (
        <span className="fx-bd-caption">
          {significant(ownRange[0], 2)} … {significant(ownRange[1], 2)}
        </span>
      )}
    </div>
  );
}

// A line over a map, on a halo: seen on its dark parts and on its light
// ones
export function OverLine({ dashed, ...ends }: { dashed: boolean; x1: number; y1: number; x2: number; y2: number }) {
  return (
    <>
      <line className="fx-bd-line-halo" {...ends} />
      <line className="fx-bd-line" data-dashed={dashed || undefined} {...ends} />
    </>
  );
}

// A cut across a map (over a Cell): its line, and its ends, which a drag
// moves (each to a pixel of the map; the cut changes as an end is let go)
export function CutEnds({ shape: [ny, nx], line, onChange, label }: { shape: [number, number]; line: Line; onChange: (line: Line) => void; label: string }) {
  // (the cut as an end is dragged, until it is let go)
  const [dragged, setDragged] = useState<Line | null>(null);
  const [a, b] = dragged ?? line;
  const pixelAt = (element: Element, clientX: number, clientY: number): Pixel => {
    const box = element.parentElement!.getBoundingClientRect();
    const x = Math.round(((clientX - box.left) / box.width) * nx - 0.5);
    const y = Math.round(ny - 0.5 - ((clientY - box.top) / box.height) * ny);
    return [Math.min(nx - 1, Math.max(0, x)), Math.min(ny - 1, Math.max(0, y))];
  };
  const end = (k: 0 | 1, [x, y]: Pixel) => (
    <span
      key={k}
      className="fx-bd-end-handle"
      data-end={k}
      role="slider"
      aria-label={`${label}: its ${k ? 'second' : 'first'} end`}
      aria-valuetext={`pixel ${x}, ${y}`}
      style={{ left: `${((x + 0.5) / nx) * 100}%`, top: `${((ny - y - 0.5) / ny) * 100}%` }}
      onPointerDown={(event) => {
        event.preventDefault();
        event.stopPropagation();
        event.currentTarget.setPointerCapture(event.pointerId);
        setDragged(dragged ?? line);
      }}
      onPointerMove={(event) => {
        if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
        const at = pixelAt(event.currentTarget, event.clientX, event.clientY);
        setDragged((current) => {
          const next = [...(current ?? line)] as Line;
          next[k] = at;
          return next;
        });
      }}
      onPointerUp={() => {
        if (dragged) onChange(dragged);
        setDragged(null);
      }}
    />
  );
  return (
    <>
      <svg className="fx-bd-over" viewBox={`0 0 ${nx} ${ny}`} preserveAspectRatio="none" aria-hidden="true">
        <OverLine dashed x1={a[0] + 0.5} y1={ny - a[1] - 0.5} x2={b[0] + 0.5} y2={ny - b[1] - 0.5} />
      </svg>
      {end(0, a)}
      {end(1, b)}
    </>
  );
}

// The room of the axes of a map (px): at its side, and at its foot, with
// their labels; and of those whose numbers say their unit, without
export const AXES = { side: 52, foot: 34 };
export const BARE_AXES = { side: 36, foot: 19 };

// The numbers of an axis from one end of a map to the other (the edges of
// its first and last pixels), about so many (at least two: one gives no
// scale), each with its unit, if given, and where it is along it (a
// fraction)
function axisTicks([from, to]: [number, number], count: number, unit: string): { text: string; at: number }[] {
  const [low, high] = [Math.min(from, to), Math.max(from, to)];
  const few = ticks(low, high, count);
  const values = few.length > 1 ? few : ticks(low, high, 2 * count);
  return values.map((t) => ({ text: `${short(t)}${unit}`, at: (t - from) / (to - from) }));
}

const within = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

// The ticks of the axis at the foot of a map of a width (px), as many as
// their numbers leave room for: each at its place, and its number inside
// the map
function footTicks(range: [number, number], width: number, unit: string): { text: string; x: number; middle: number }[] {
  const most = Math.max(2, Math.floor(width / 50));
  for (let count = most; ; count--) {
    const placed = axisTicks(range, count, unit).map(({ text, at }) => {
      const half = 4 * text.length;
      return { text, x: at * width, middle: within(at * width, half, width - half), half };
    });
    const apart = placed.every((tick, i) => i === 0 || Math.abs(tick.middle - placed[i - 1].middle) >= tick.half + placed[i - 1].half);
    if (apart || count === 1) return placed;
  }
}

// The axis at the foot of a map of a width (px), from its left to its
// right edge: with its label, or its unit after each number
export function FootAxis({ range, width, label, unit = '' }: { range: [number, number]; width: number; label: string; unit?: string }) {
  const { foot } = unit ? BARE_AXES : AXES;
  return (
    <svg className="fx-bd-axes fx-bd-foot" width={width} height={foot} viewBox={`0 0 ${width} ${foot}`} role="img" aria-label={label}>
      {footTicks(range, width, unit).map(({ text, x, middle }) => (
        <g key={text}>
          <line x1={x} x2={x} y1={0} y2={4} />
          <text x={middle} y={15} textAnchor="middle">
            {text}
          </text>
        </g>
      ))}
      {!unit && (
        <text x={width / 2} y={30} textAnchor="middle">
          {label}
        </text>
      )}
    </svg>
  );
}

// The axis at the side of a map of a height (px), from its bottom to its
// top edge, so too
export function SideAxis({ range, height, label, unit = '' }: { range: [number, number]; height: number; label: string; unit?: string }) {
  const { side } = unit ? BARE_AXES : AXES;
  return (
    <svg className="fx-bd-axes fx-bd-side" width={side} height={height} viewBox={`0 0 ${side} ${height}`} role="img" aria-label={label}>
      {axisTicks(range, Math.max(2, Math.floor(height / 36)), unit).map(({ text, at }) => (
        <g key={text}>
          <line x1={side - 4} x2={side} y1={(1 - at) * height} y2={(1 - at) * height} />
          <text x={side - 7} y={within((1 - at) * height + 4, 10, height - 2)} textAnchor="end">
            {text}
          </text>
        </g>
      ))}
      {!unit && (
        <text x={10} y={height / 2} transform={`rotate(-90 10 ${height / 2})`} textAnchor="middle">
          {label}
        </text>
      )}
    </svg>
  );
}

// The label of a row of the board: what it is (the data; a model, in its
// colour, none: the board's; or its residuals), with a line under it (e.g.
// the reduced χ² of the model, or the rms of the residuals)
export function RowLabel({ kind, name, note, colour = null }: { kind: 'data' | 'model' | 'residual'; name: string; note?: string; colour?: string | null }) {
  return (
    <div className="fx-bd-row" data-kind={kind} style={modelColour(colour)}>
      <span className="fx-bd-row-name">
        <i aria-hidden="true" />
        {kind === 'residual' ? name : <b>{name}</b>}
      </span>
      {note && <small>{note}</small>}
    </div>
  );
}

// The readout of a view: what is under the cursor (its place, then each
// value), or what to do (over its maps, or another hint)
export function Readout({ children, hint = 'Hover a map: the data and the model there, and what is left.' }: { children: ReactNode | null; hint?: string }) {
  return <div className="fx-bd-readout">{children ?? <span>{hint}</span>}</div>;
}

// A value of the readout, its name and its number (and its error), of a
// model in its colour (none: the board's), if of one
export function ReadValue({ name, value, error, unit, model = false, colour = null }: { name: string; value: number | undefined; error?: number; unit?: string; model?: boolean; colour?: string | null }) {
  return (
    <span className="fx-bd-value" data-model={model || undefined} style={modelColour(colour)}>
      {name}{' '}
      <b>
        {value === undefined || !Number.isFinite(value) ? '—' : short(value)}
        {error !== undefined && Number.isFinite(error) ? ` ± ${short(error)}` : ''}
      </b>
      {unit ? ` ${unit}` : ''}
    </span>
  );
}

// The style that gives what is of a model its colour (none: the board's)
export function modelColour(colour: string | null): CSSProperties | undefined {
  return colour ? ({ '--fx-model': colour } as CSSProperties) : undefined;
}

// A number of the board, short: 3 significant digits, or whole from 1000
export function short(value: number): string {
  const size = Math.abs(value);
  if (size >= 1000) return value.toFixed(0);
  if (size !== 0 && size < 1e-3) return value.toExponential(1).replace('e+', 'e');
  return String(Number(value.toPrecision(3)));
}

// The rms of residuals (finite values of several maps), as a row says it:
// over the noise, in σ, or else in their unit (none: σ)
export function rmsText(maps: (Float32Array | undefined)[], unit: string | null = null): string | undefined {
  let sum = 0;
  let count = 0;
  for (const values of maps) {
    if (!values) return undefined;
    for (const v of values) {
      if (Number.isFinite(v)) {
        sum += v * v;
        count++;
      }
    }
  }
  if (!count) return undefined;
  const rms = Math.sqrt(sum / count);
  return unit === null ? `rms ${rms.toFixed(2)}σ` : `rms ${short(rms)}${unit ? ` ${unit}` : ''}`;
}
