// The parts of the pictures of a board (see Board): its state, the bar of
// their tools, the room that they share, a map with its name, its marks and
// the cursor of its view, their colour bars, the ends of a cut to drag, and
// what the bar at the foot of the page reads under the pointer.
import { useElementSize } from '@mantine/hooks';
import {
  createContext,
  useContext,
  useState,
  type CSSProperties,
  type ReactNode,
  type RefObject,
} from 'react';
import type { SetupObserved } from '../../api/queries';
import { ColourBar } from '../../components/ColourBar';
import { UNSTRETCHED, useStretches, type Stretch } from '../../components/colours';
import { MapField, PictureName } from '../../components/MapPanel';
import { MapView, type useZoom, type ZoomView } from '../../components/MapView';
import { upperFirst } from '@mantine/hooks';
import { significant, tickText, ticks } from '../../components/format';
import { Compass, SkyMarks, type Beam } from '../../components/SkyMarks';
import type { SkyFrame } from '../../components/sky';
import { Caret } from '../../components/ui/basics';
import { Check } from '../../components/ui/inputs';
import { DropMenu, type MenuEntry } from '../../components/ui/overlays';
import { InPlace } from '../../components/ui/places';
import { ToolBar, ToolMenu } from '../../components/ui/views';
import { psfEllipse } from '../observation/model';
import {
  arranged,
  GAP,
  HANG,
  sideOf,
  type Arrangement,
  type Cell,
  type Room,
  type Slot,
} from './layout';
import {
  levelsText,
  residualRange,
  rmsText,
  short,
  type BoardModel,
  type ItemArrays,
  type Line,
  type Pixel,
  type ResidualMode,
} from './model';

// ---------------------------------------------------------------------------
// Its state

// The views of a board: of a cube, of maps, of the spectra of a slit and of
// regions; and of any, the curves of its models; of a run, the posterior of
// a sampler and its progress; of several, their merits and their values
export type View =
  | 'cube'
  | 'pv'
  | 'moments'
  | 'maps'
  | 'slit'
  | 'regions'
  | 'curves'
  | 'posterior'
  | 'progress'
  | 'merits'
  | 'values';

// What the views of an observation mark: the part of its field shown, the
// channel, the pixel whose spectrum is, the cuts of a cube (along the axes
// of its galaxy, or drawn, with its ends), the cut across maps, the line
// that moments are about, and the first region shown (null: none chosen)
export interface Marks {
  zoom: ZoomView | null;
  channel: number | null;
  pixel: Pixel | null;
  cut: 'axes' | 'drawn';
  drawn: Line | null;
  across: Line | null;
  line: string | null;
  region: number;
}

const NO_MARKS: Marks = {
  zoom: null,
  channel: null,
  pixel: null,
  cut: 'axes',
  drawn: null,
  across: null,
  line: null,
  region: 0,
};

// What a board shows, kept as it shows other models (e.g. another run of a
// fit): the view (null: the first), the text in its place (its key; null:
// none), whether the contours of the models are on every picture, how the
// residuals are, and what is marked of each observation, by a key of it
export interface BoardState {
  view: View | null;
  text: string | null;
  contours: boolean;
  mode: ResidualMode;
  marks: Record<string, Marks>;
}

export function useBoardState() {
  return useState<BoardState>({
    view: null,
    text: null,
    contours: false,
    mode: 'sigma',
    marks: {},
  });
}

type Zoom = ReturnType<typeof useZoom>;

// What a view of a board is given: its models (the first gives the data,
// the same for all), whether they are several (each of its own run, not a
// part of one alone), the state of the board, what is marked of its
// observation, and the field of its maps of the sky
export interface ViewProps {
  models: BoardModel[];
  several: boolean;
  state: BoardState;
  onState: (change: Partial<BoardState>) => void;
  marks: Marks;
  onMarks: (change: Partial<Marks>) => void;
  field: { frame: SkyFrame | null; zoom: Zoom };
}

export function marksOf(state: BoardState, key: string): Marks {
  return state.marks[key] ?? NO_MARKS;
}

// ---------------------------------------------------------------------------
// Its bar

// What the bar of every view of a board has: the tools that come first of
// those of an observation (e.g. which is shown), and what it exports; and
// the pictures of the view (what a figure of it is of)
export const BoardTools = createContext<{
  first: ReactNode;
  entries: MenuEntry[];
  body: RefObject<HTMLDivElement | null>;
} | null>(null);

function useBoardTools() {
  const tools = useContext(BoardTools);
  if (tools === null) throw new Error('a view of a board is out of its board');
  return tools;
}

// The bar of the tools of a view: those that come first, if it is of the
// observation, its own, and at its end the field of its maps, if it has
// one, and Export (more: what it exports of its own)
export function BoardBar({
  field,
  ofObservation = true,
  more = [],
  children,
}: {
  field?: ViewProps['field'];
  ofObservation?: boolean;
  more?: MenuEntry[];
  children?: ReactNode;
}) {
  const { first, entries } = useBoardTools();
  return (
    <ToolBar
      end={
        <>
          {field && <MapField look={field} />}
          <ToolMenu label="Export" text="Export" entries={[...entries, ...more]} />
        </>
      }
    >
      {ofObservation && first}
      {children}
    </ToolBar>
  );
}

// A menu of the tools that says what is chosen in it
export function PickTool({
  label,
  text,
  entries,
}: {
  label: string;
  text: string;
  entries: MenuEntry[];
}) {
  return (
    <DropMenu
      label={label}
      entries={entries}
      target={
        <button type="button" className="tool-text" title={label}>
          {text}
          <Caret />
        </button>
      }
    />
  );
}

// What is wrong with what a board shows, a line each
export function Alerts({ lines }: { lines: string[] }) {
  return lines.map((line) => (
    <p key={line} className="board-alert" role="alert">
      {line}
    </p>
  ));
}

// Whether the contours of the models are on every picture (errors: whether
// the data have errors, which their levels are of)
export function ContoursTool({
  state,
  onState,
  errors,
}: Pick<ViewProps, 'state' | 'onState'> & { errors: boolean }) {
  return (
    <span title={upperFirst(levelsText(errors))}>
      <Check
        label="Model contours"
        checked={state.contours}
        onChange={(contours) => onState({ contours })}
      />
    </span>
  );
}

// ---------------------------------------------------------------------------
// Its room

// The room of the pictures of a view, which are given its size; rolls: they
// can be taller than it; caption: what only its figures say (see export),
// as the page has it elsewhere
export function BoardBody({
  rolls = false,
  caption = [],
  children,
}: {
  rolls?: boolean;
  caption?: string[];
  children: (room: Room) => ReactNode;
}) {
  const { ref, width, height } = useElementSize();
  const { body } = useBoardTools();
  return (
    <div className="board-body" data-rolls={rolls || undefined}>
      <div className="board-room" ref={ref} aria-hidden="true" />
      <div className="board-pictures" ref={body}>
        {width > 0 && children({ width, height })}
        {caption.length > 0 && <p className="board-caption">{caption.join(' · ')}</p>}
      </div>
    </div>
  );
}

// What a figure of the models says of them: the reduced χ² of one (those of
// several are beside their names), and the levels of the contours, if any
export function captionOf(
  models: BoardModel[],
  several: boolean,
  contours: boolean,
  errors: boolean,
): string[] {
  const { chi2 } = models[0];
  return [
    ...(!several && chi2 !== null ? [`χ²ᵣ ${significant(chi2, 4)}`] : []),
    ...(contours ? [`contours of the model ${levelsText(errors)}`] : []),
  ];
}

// The name of a block of pictures (e.g. of a cut), over it, what is said of
// it (with more in its tooltip), and what else goes beside it
export const HEAD = 30;

export function BlockHead({
  title,
  about,
  hint,
  children,
}: {
  title: string;
  about?: string;
  hint?: string;
  children?: ReactNode;
}) {
  return (
    <header className="board-head" title={hint}>
      <h2>{title}</h2>
      {about && <span>{about}</span>}
      {children}
    </header>
  );
}

// The pictures of the data and the models of a view: those there are
export function slotsOf(
  models: BoardModel[],
  has: { data: boolean; residual: (model: number) => boolean },
): Slot[] {
  const order = [...models.keys()].sort(
    (a, b) => Number(models[b].part ?? false) - Number(models[a].part ?? false),
  );
  return [
    ...(has.data ? [{ kind: 'data' as const, model: 0 }] : []),
    ...order.map((model) => ({ kind: 'model' as const, model })),
    ...order
      .filter((model) => !models[model].part && has.residual(model))
      .map((model) => ({ kind: 'residual' as const, model })),
  ];
}

// The name of a picture: of the data, or of a model (with the mark of its
// colour, among several) or its residuals
export function slotName({ kind, model }: Slot, models: BoardModel[], several: boolean): ReactNode {
  if (kind === 'data') return 'Data';
  const { name, colour } = models[model];
  if (kind === 'residual') return several ? `${name}, residual` : 'Residual';
  return several ? (
    <>
      <i className="board-dot" style={{ background: colour }} />
      {name}
    </>
  ) : (
    name
  );
}

// What is said of a picture beside its name: of a model, what it is (e.g.
// at the start values), or of several, the reduced χ² of the data; of
// residuals (their values), their rms
export function slotAbout(
  { kind, model }: Slot,
  models: BoardModel[],
  several: boolean,
  mode: ResidualMode,
  values: Float32Array | undefined,
): string | undefined {
  if (kind === 'data') return undefined;
  if (kind === 'residual') return rmsText(values, mode);
  const { chi2, about } = models[model];
  return about ?? (several && chi2 !== null ? `χ²ᵣ ${significant(chi2, 4)}` : undefined);
}

// What a picture shows, for its label
export function slotLabel({ kind, model }: Slot, models: BoardModel[]): string {
  return kind === 'data'
    ? 'The data'
    : `${models[model].name}${kind === 'residual' ? ', the residual' : ''}`;
}

// (a row of pictures after another has a gap over it, a row of bars none)
const placeStyle = ({ row, column, span }: Cell): CSSProperties => ({
  gridRow: String(row),
  gridColumn: `${column} / span ${span}`,
  marginTop: row > 1 && row % 2 === 1 ? GAP : undefined,
});

// Pictures in their grid (see arranged), their colour bars under them, and
// the spectrum in its place, if they have one (its height the room it is
// left; or else null)
export function Pictures({
  layout,
  side,
  slots,
  picture,
  bar,
  residualBar,
  spectrum,
}: {
  layout: Arrangement;
  // The width of a picture (px)
  side: number;
  slots: Slot[];
  picture: (slot: Slot, first: boolean) => ReactNode;
  bar: ReactNode;
  residualBar: ReactNode;
  spectrum?: ReactNode;
}) {
  const { columns, places, spectrum: at, alone } = layout;
  // (the numbers of a spectrum in the second column hang in the gap)
  const hangs = spectrum != null && !alone && at.column > 1;
  return (
    <div
      className="board-grid"
      style={{
        gridTemplateColumns: hangs ? `${side}px minmax(0, 1fr)` : `repeat(${columns}, ${side}px)`,
        columnGap: hangs ? HANG + 6 : GAP,
      }}
    >
      {slots.map((slot, i) => (
        <div key={`${slot.kind}${slot.model}`} style={placeStyle(places[i])}>
          {picture(slot, i === 0)}
        </div>
      ))}
      {bar && (
        <div className="board-bar" style={placeStyle(layout.bar)}>
          {bar}
        </div>
      )}
      {residualBar && layout.residualBar && (
        <div className="board-bar" style={placeStyle(layout.residualBar)}>
          {residualBar}
        </div>
      )}
      {spectrum != null && (
        // (alone, as wide as all of them; else as tall as a row and its bar)
        <div
          style={{
            ...placeStyle(at),
            ...(alone ? { gridColumn: `${at.column} / -1` } : { gridRow: `${at.row} / span 2` }),
          }}
        >
          {spectrum}
        </div>
      )}
    </div>
  );
}

// The layout of the pictures of a view in its room
export function layoutIn(
  room: Room,
  slots: Slot[],
  several: boolean,
  rolls = false,
): { side: number; layout: Arrangement } {
  const { side, wide } = sideOf(room, slots, several, rolls);
  return { side, layout: arranged(slots, several, wide) };
}

// ---------------------------------------------------------------------------
// Its colours

// The stretches of the colours of a view: of its data and models, and of
// its residuals, each kept for a key (e.g. a moment)
export function useBoardColours(
  key: string,
): Record<'values' | 'residual', { stretch: Stretch; onStretch: (stretch: Stretch) => void }> {
  const [values, setValues] = useStretches(`${key}/values`);
  const [residual, setResidual] = useStretches(`${key}/residual`);
  return {
    values: { stretch: values, onStretch: setValues },
    residual: { stretch: residual, onStretch: setResidual },
  };
}

type Colours = ReturnType<typeof useBoardColours>['values'];

export function Bar({
  range,
  diverging = false,
  unit,
  colours,
}: {
  range: [number, number] | null;
  diverging?: boolean;
  unit: ReactNode;
  colours: Colours;
}) {
  return (
    <ColourBar
      range={range}
      diverging={diverging}
      unit={unit}
      stretch={colours.stretch}
      onReset={() => colours.onStretch(UNSTRETCHED)}
    />
  );
}

// The bar of residuals (data: the range of the colours of the data), its
// unit a menu of how they are shown: over the noise, if they can be, or in
// the unit of the data
export function ResidualBar({
  item,
  mode,
  onMode,
  data,
  unit,
  colours,
}: {
  item: ItemArrays;
  mode: ResidualMode;
  onMode: (mode: ResidualMode) => void;
  data: [number, number] | null;
  unit: string;
  colours: Colours;
}) {
  const shown = shownMode(item, mode);
  const inData = unit || 'as the data';
  const units = item.residual ? (
    <DropMenu
      label="The unit of the residual"
      at="end"
      entries={[
        {
          label: 'σ',
          description: 'Over the noise',
          current: shown === 'sigma',
          onClick: () => onMode('sigma'),
        },
        {
          label: inData,
          description: 'Data less model',
          current: shown === 'difference',
          onClick: () => onMode('difference'),
        },
      ]}
      target={
        <button
          type="button"
          className="board-unit"
          title="The unit of the residual"
          data-export="text"
        >
          {shown === 'sigma' ? 'σ' : inData}
          <Caret />
        </button>
      }
    />
  ) : (
    unit
  );
  return <Bar range={residualRange(shown, data)} diverging unit={units} colours={colours} />;
}

// How the residuals of an item are shown: over the noise only if they can be
export function shownMode(item: ItemArrays, mode: ResidualMode): ResidualMode {
  return item.residual ? mode : 'difference';
}

// ---------------------------------------------------------------------------
// A map

// The contours of a model over a map: a path in its pixels, of the model
// over the errors of the data, in its colour
export interface Contour {
  key: string;
  d: string;
  colour: string;
}

export interface OnSky {
  frame: SkyFrame;
  beam: Beam | null;
}

// The marks of the maps of an observation (its beam: its PSF at its half
// maximum; none without a frame)
export function onSky(observed: SetupObserved, frame: SkyFrame | null): OnSky | null {
  const psf = psfEllipse(observed.psf);
  return frame && { frame, beam: psf && { ...psf, name: 'PSF' } };
}

export function BoardMap({
  title,
  about,
  values,
  shape: [ny, nx],
  range,
  diverging = false,
  size: [width, height],
  zoom = null,
  sky = null,
  contours = [],
  colours,
  mark = null,
  cursor,
  onCursor,
  onPick,
  axes,
  label,
  lines,
  children,
}: {
  title: ReactNode;
  about?: ReactNode;
  // Its values (ny by nx; none yet: a wait), over a range of colours
  // (null: not known yet)
  values: Float32Array | undefined;
  shape: [number, number];
  range: [number, number] | null;
  diverging?: boolean;
  // (of the map on the page, px)
  size: [number, number];
  // The part of the sky shown (null: all of it, stretched to its size, e.g.
  // of a cut); wheel: whether the wheel zooms it (else it rolls the page)
  zoom?: { of: Zoom; wheel: boolean } | null;
  // Its marks: north and east, the beam and a scale (of the first map of a
  // view)
  sky?: OnSky | null;
  contours?: Contour[];
  colours: Colours;
  // The pixel picked, and that under the pointer on any map of the view
  mark?: Pixel | null;
  cursor: Pixel | null;
  onCursor: (pixel: Pixel | null) => void;
  onPick?: (pixel: Pixel) => void;
  // The numbers about it: under it, and hung at its left
  axes?: ReactNode;
  label: string;
  // What goes over it in its pixels, and in its box
  lines?: ReactNode;
  children?: ReactNode;
}) {
  const shown = zoom?.of.shown ?? [0, nx - 1, 0, ny - 1];
  const [x0, x1, y0, y1] = shown;
  return (
    <figure className="board-figure" style={{ width }}>
      <PictureName title={title} about={about} />
      <div className="board-map" style={{ height }}>
        {values && range && values.length === nx * ny ? (
          <MapView
            values={values}
            shape={[ny, nx]}
            range={range}
            diverging={diverging}
            window={shown}
            onPick={onPick && ((x, y) => onPick([x, y]))}
            onHover={onCursor}
            onZoom={zoom?.wheel ? zoom.of.zoomAt : undefined}
            onPan={zoom?.of.panBy}
            onWhole={zoom?.of.whole}
            {...colours}
            label={label}
          />
        ) : (
          <div className="gx-map-wait" />
        )}
        <svg
          className="board-over"
          viewBox={`${x0} ${ny - 1 - y1} ${x1 - x0 + 1} ${y1 - y0 + 1}`}
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          {contours.map(({ key, d, colour }) => (
            <g key={key} style={{ stroke: colour }}>
              <path className="board-halo" d={d} />
              <path d={d} />
            </g>
          ))}
          {lines}
          {mark && (
            <rect className="board-mark" x={mark[0]} y={ny - 1 - mark[1]} width={1} height={1} />
          )}
          {cursor && cursor[0] < nx && cursor[1] < ny && (
            <g className="board-cross">
              <path
                d={`M${x0} ${ny - cursor[1] - 0.5}H${x1 + 1}M${cursor[0] + 0.5} ${ny - 1 - y1}V${ny - y0}`}
              />
              <rect x={cursor[0]} y={ny - 1 - cursor[1]} width={1} height={1} />
            </g>
          )}
        </svg>
        {sky && <SkyMarks frame={sky.frame} across={x1 - x0 + 1} beam={sky.beam} />}
        {sky && <Compass rota={sky.frame.rota} />}
        {children}
      </div>
      {axes}
    </figure>
  );
}

// The numbers of the axes of a cut of a size (px): under it its offsets,
// and hung at its left, if it is the first of its row, what is up it (its
// channels, with their unit)
export const CUT_FOOT = 20;

export function CutAxes({
  size: [width, height],
  across,
  up,
  unit,
  upUnit,
}: {
  size: [number, number];
  across: [number, number];
  up: [number, number] | null;
  unit: string;
  upUnit: string;
}) {
  const at = (value: number, [from, to]: [number, number]) => (value - from) / (to - from);
  const marks = (ends: [number, number], count: number) => {
    const [low, high] = [Math.min(...ends), Math.max(...ends)];
    return ticks(low, high, count).filter((value) => value >= low && value <= high);
  };
  return (
    <svg className="board-axes" width={width} height={CUT_FOOT} aria-hidden="true">
      {marks(across, Math.max(2, Math.floor(width / 80))).map((value) => {
        const text = `${short(value)}${unit}`;
        const half = 3.4 * text.length;
        return (
          <text
            key={value}
            x={Math.min(width - half, Math.max(half, at(value, across) * width))}
            y={15}
            textAnchor="middle"
          >
            {text}
          </text>
        );
      })}
      {up &&
        marks(up, Math.max(2, Math.floor(height / 45))).map((value, _, all) => (
          <text key={value} x={-6} y={-at(value, up) * height + 4} textAnchor="end">
            {tickText(value, all)}
          </text>
        ))}
      {up && (
        <text
          x={-HANG + 13}
          y={-height / 2}
          transform={`rotate(-90 ${-HANG + 13} ${-height / 2})`}
          textAnchor="middle"
        >
          {upUnit}
        </text>
      )}
    </svg>
  );
}

// ---------------------------------------------------------------------------
// Cuts

// A line over a map, on a halo: seen on its dark parts and on its light
// ones
export function CutLine({ line: [a, b], ny }: { line: Line; ny: number }) {
  const d = `M${a[0] + 0.5} ${ny - a[1] - 0.5}L${b[0] + 0.5} ${ny - b[1] - 0.5}`;
  return (
    <g className="board-cut">
      <path className="board-halo" d={d} />
      <path d={d} />
    </g>
  );
}

// The ends of a cut across a map (its shape, and the part of it shown),
// which a drag moves, each to a pixel of the map; the cut changes as they
// move, and as one is let go (done)
export function CutEnds({
  shape: [ny, nx],
  zoom,
  line,
  onChange,
}: {
  shape: [number, number];
  zoom: Zoom;
  line: Line;
  onChange: (line: Line) => void;
}) {
  const [x0, x1, y0, y1] = zoom.shown;
  const [w, h] = [x1 - x0 + 1, y1 - y0 + 1];
  const pixelAt = (element: Element, clientX: number, clientY: number): Pixel => {
    const box = element.parentElement!.getBoundingClientRect();
    const x = Math.round(x0 + ((clientX - box.left) / box.width) * w - 0.5);
    const y = Math.round(y1 + 0.5 - ((clientY - box.top) / box.height) * h);
    return [Math.min(nx - 1, Math.max(0, x)), Math.min(ny - 1, Math.max(0, y))];
  };
  return line.map(([x, y], k) => {
    const [left, top] = [(x + 0.5 - x0) / w, (y1 + 0.5 - y) / h];
    if (left < 0 || left > 1 || top < 0 || top > 1) return null;
    return (
      <span
        key={k}
        className="board-end"
        role="slider"
        aria-label={`The ${k ? 'second' : 'first'} end of the cut`}
        aria-valuenow={Math.round(x)}
        aria-valuetext={`Pixel ${Math.round(x)}, ${Math.round(y)}`}
        title="Drag this end of the cut"
        style={{ left: `${100 * left}%`, top: `${100 * top}%` }}
        onPointerDown={(event) => {
          event.preventDefault();
          event.stopPropagation();
          event.currentTarget.setPointerCapture(event.pointerId);
        }}
        onPointerMove={(event) => {
          if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
          const next: Line = [...line];
          next[k] = pixelAt(event.currentTarget, event.clientX, event.clientY);
          onChange(next);
        }}
      />
    );
  });
}

// ---------------------------------------------------------------------------
// What is under the pointer

// The data and the models at a point of a view, in the bar at the foot of
// the page: where it is, the data (± their error), and each model with its
// residual (that of a part of it alone says nothing): in σ, if they are
// shown so, and of one model also in the unit of the data
export function BoardReadout({
  place,
  data,
  error,
  models,
  unit,
}: {
  place: string[];
  data?: number;
  error?: number;
  models: { model: BoardModel; value?: number; sigma?: number }[];
  unit: string;
}) {
  const known = (value: number | undefined): value is number =>
    value !== undefined && Number.isFinite(value);
  const several = models.filter(({ model }) => !model.part).length > 1;
  const texts = [
    ...place,
    ...(data === undefined
      ? []
      : [
          known(data)
            ? `data ${short(data)}${known(error) ? ` ± ${short(error)}` : ''}`
            : 'no data',
        ]),
    ...models.flatMap(({ model, value, sigma }) => {
      const name = several ? model.name : model.name.toLowerCase();
      if (!known(value)) return [`${name} none`];
      if (model.part || !known(data)) return [`${name} ${short(value)}`];
      const left = short(data - value);
      const over = known(sigma) ? `${short(sigma)}σ` : null;
      return several
        ? [`${name} ${short(value)} (residual ${over ?? left})`]
        : [`${name} ${short(value)}`, `residual ${left}${over ? ` (${over})` : ''}`];
    }),
    ...(unit ? [unit] : []),
  ];
  return <InPlace name="readout">{texts.join(' · ')}</InPlace>;
}

// The value of a map at a pixel (none of a map not read)
export function valueAt(
  values: Float32Array | undefined,
  nx: number,
  [x, y]: Pixel,
): number | undefined {
  return values?.[y * nx + x];
}
