// The parts of the pictures of a board (see Board): its state, the bar of
// their tools, the room that they share, their colour bars, and what the bar
// at the foot of the page reads under the pointer.
import { useElementSize } from '@mantine/hooks';
import {
  createContext,
  useContext,
  useState,
  type CSSProperties,
  type ReactNode,
  type RefObject,
} from 'react';
import { upperFirst } from '@mantine/hooks';
import { psfEllipse } from '@/entities/observation/observationOptions';
import type { SetupObserved } from '@/shared/api/queries';
import { short, significant } from '@/shared/lib/format';
import type { SkyFrame } from '@/shared/lib/sky';
import { ColourBar } from '@/shared/map/ColourBar';
import { MapField } from '@/shared/map/MapPanel';
import type { Line, Pixel } from '@/shared/map/cut';
import { useStretch, type Stretching } from '@/shared/map/stretch';
import type { useZoom, ZoomView } from '@/shared/map/useZoom';
import type { Sky } from '@/shared/map/SkyMarks';
import { HANG } from '@/shared/plot/frame';
import { Checkbox } from '@/shared/ui/field/Checkbox';
import { Caret } from '@/shared/ui/icons/signs';
import { Menu } from '@/shared/ui/overlay/Menu';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { InPlace } from '@/shared/ui/slots';
import { ToolBar, ToolMenu } from '@/shared/ui/view/ToolBar';
import { arranged, GAP, sideOf, type Arrangement, type Cell, type Room, type Slot } from './layout';
import {
  levelsText,
  residualRange,
  rmsText,
  type BoardModel,
  type ItemArrays,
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
          <ToolMenu side="end" label="Export" text="Export" entries={[...entries, ...more]} />
        </>
      }
    >
      {ofObservation && first}
      {children}
    </ToolBar>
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
      <Checkbox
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
        {caption.length > 0 && (
          <p className="board-caption" data-export="only">
            {caption.join(' · ')}
          </p>
        )}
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
export function useBoardColours(key: string): Record<'values' | 'residual', Stretching> {
  return { values: useStretch(`${key}/values`), residual: useStretch(`${key}/residual`) };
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
  colours: Stretching;
}) {
  const shown = shownMode(item, mode);
  const inData = unit || 'as the data';
  const units = item.residual ? (
    <Menu
      label="The unit of the residual"
      side="end"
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
        <button type="button" className="board-unit" title="The unit of the residual">
          {shown === 'sigma' ? 'σ' : inData}
          <Caret />
        </button>
      }
    />
  ) : (
    unit
  );
  return <ColourBar range={residualRange(shown, data)} diverging unit={units} {...colours} />;
}

// How the residuals of an item are shown: over the noise only if they can be
export function shownMode(item: ItemArrays, mode: ResidualMode): ResidualMode {
  return item.residual ? mode : 'difference';
}

// The marks of the maps of an observation (its beam: its PSF at its half
// maximum; none without a frame)
export function onSky(observed: SetupObserved, frame: SkyFrame | null): Sky | null {
  const psf = psfEllipse(observed.psf);
  return frame && { frame, beam: psf && { ...psf, name: 'PSF' } };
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
