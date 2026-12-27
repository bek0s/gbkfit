// The views of the board (see Board), of its models against the data of
// one observation: of a cube, its channels, cuts through it (PV: along the
// major and minor axes of the first model, or drawn), its global profile
// and the spectra of pixels pinned (Spectra) and its moments; of moment
// maps or an image, its maps, and a cut across them; of the spectra of a
// slit, one cut; of those of regions, a plot of each. Each has its bar (its
// options), its readout and its grid: rows the data, then of each model
// its model and its residuals (over the noise, or the data minus the
// model), in its colour; columns where they are compared.
import { upperFirst, useElementSize } from '@mantine/hooks';
import { Fragment, useState, type ReactNode } from 'react';
import { useChannelsOf, useMaps, useMomentsOf, useProfilesOf, usePVs, useSpectra, type PVDiagram } from '../../api/queries';
import { ColourBar } from '../../components/ColourBar';
import { contourPath } from '../../components/contour';
import { mapUnit, SNR } from '../../components/CubeViewer';
import { LinePick, lineShown } from '../../components/LinePick';
import { significant, ticks } from '../../components/format';
import { robustRange, type Colours } from '../../components/MapPanel';
import { directionOf, frameOf, pixelOf, skyAlong, skyOf, type SkyFrame } from '../../components/sky';
import { unitText } from '../../components/units';
import { IconButton } from '../../components/ui/basics';
import { Segments } from '../../components/ui/inputs';
import { StepSlider } from '../../components/ui/sliders';
import {
  AXES,
  BARE_AXES,
  CELL,
  Cell,
  CutEnds,
  FootAxis,
  frameIn,
  mapSize,
  modelColour,
  onSky,
  OverLine,
  ReadValue,
  Readout,
  RESIDUAL_SIGMAS,
  residualOf,
  residualRange,
  subjectOf,
  RowLabel,
  rmsText,
  short,
  SideAxis,
  ViewBar,
  type BoardModel,
  type Cursor,
  type ItemArrays,
  type Line,
  type Marks,
  type ObservedArray,
  type OnSky,
  type Pixel,
  type ResidualMode,
  type ViewProps,
} from './BoardParts';

// The levels of the contours of the models on the data: in σ of the data,
// or without errors, fractions of the brightest of each model
const SIGMA_LEVELS = [3, 6, 12, 24];
const PEAK_LEVELS = [1 / 16, 1 / 8, 1 / 4, 1 / 2];

// The channels side by side, and as contours (two rows of them)
const SIDE_CHANNELS = 6;
const CONTOUR_CHANNELS = 12;

// The most plots of the spectra of regions at once
const MOST_REGIONS = 12;

// The width of the labels of the rows (px), and the size of the maps
// beside the plots (where the cuts go, where the spectra are pinned)
const LABELS = 126;
const LOCATOR = 200;

// The most spectra pinned (the next takes the place of the first), and how
// near a pin a click takes it off (px on the screen)
const MOST_PINS = 4;
const PIN_REACH = 7;

// A row of a grid: the data, or of a model (by its index), its model or
// its residuals
type Row = { kind: 'data' } | { kind: 'model' | 'residual'; model: number };

// Whether the observation of the models has data (of a setup without a
// dataset, the models are all there is)
function hasData(models: BoardModel[]): boolean {
  return models.some(({ items }) => items.some((item) => item.data !== undefined));
}

// The rows of a grid of models: the data, if there are, a part of a model
// alone, if shown, beside them, then of each other its model and its
// residuals, if shown and it has them (of its item of the view, see item)
function rowsOf(models: BoardModel[], residuals: boolean, has: (model: number) => boolean): Row[] {
  const rows = models.map((_, m): Row[] => [{ kind: 'model', model: m }, ...(residuals && has(m) ? [{ kind: 'residual' as const, model: m }] : [])]);
  return [...(hasData(models) ? [{ kind: 'data' as const }] : []), ...rows.filter((_, m) => models[m].part).flat(), ...rows.filter((_, m) => !models[m].part).flat()];
}

// The cube of an observation (its item with channels)
function cubeOf(items: ItemArrays[]): ItemArrays {
  return items.find((item) => item.model.shape[2] > 1) ?? items[0];
}

// Where a pixel of an observation is: its pixel, and on the sky, from the
// pixel the model measures positions from (arcsec), if known
function placeText(frame: SkyFrame | null, x: number, y: number): string {
  if (!frame) return `pixel ${x}, ${y}`;
  const [dx, dy] = skyOf([x, y], frame);
  return `pixel ${x}, ${y} · ${short(dx)}″, ${short(dy)}″`;
}

// The pixels of the model's centre on the grid of an observation, if known
function centrePixel(frame: SkyFrame | null, centre: number[] | null | undefined): [number, number] | null {
  if (!frame || !centre || centre.length < 2) return null;
  return pixelOf([centre[0], centre[1]], frame);
}

// An angle, as a readout says it (degrees, to a tenth)
function angleText(angle: number): string {
  return `${Math.round(angle * 10) / 10 + 0}°`;
}

// The columns of a grid of maps of a width (px): each as wide as its maps,
// or its head
function columnsOf(count: number, width: number): string {
  return `repeat(${count}, minmax(${width}px, max-content))`;
}

// The angle on the pixels of the direction from a pixel to another
// (degrees, from +y towards -x)
function angleOf([[x0, y0], [x1, y1]]: Line): number {
  return (Math.atan2(-(x1 - x0), y1 - y0) * 180) / Math.PI;
}

// The cut across a map of a shape (nx, ny) and a frame through a pixel at
// a position angle (through the middle of the map, if the pixel is off
// it), its ends a fraction of the map from it (each on the map), or
// without an angle, across the middle of the map
function cutThrough([nx, ny]: number[], frame: SkyFrame | null, pixel: [number, number] | null, pa: number | null, fraction: number): Line {
  const middle: [number, number] = [(nx - 1) / 2, (ny - 1) / 2];
  const centre = pixel && pixel[0] >= 0 && pixel[1] >= 0 && pixel[0] <= nx - 1 && pixel[1] <= ny - 1 ? pixel : middle;
  if (pa === null) {
    const y = Math.round((ny - 1) / 2);
    return [
      [Math.round(nx * (0.5 - fraction)), y],
      [Math.round(nx * (0.5 + fraction) - 1), y],
    ];
  }
  const [dx, dy] = directionOf(pa, frame);
  const half = (Math.min(nx * skyAlong([1, 0], frame), ny * skyAlong([0, 1], frame)) * fraction) / skyAlong([dx, dy], frame);
  const clamp = (value: number, n: number) => Math.min(n - 1, Math.max(0, Math.round(value)));
  return [
    [clamp(centre[0] - half * dx, nx), clamp(centre[1] - half * dy, ny)],
    [clamp(centre[0] + half * dx, nx), clamp(centre[1] + half * dy, ny)],
  ];
}

// A value of a map at a pixel (none beyond it)
function at(values: Float32Array | undefined, nx: number, x: number, y: number): number | undefined {
  return values?.[y * nx + x];
}

// The value of a model at a point of a view, for the readout, and its
// residual over the noise (in σ), if shown
interface ModelValue {
  model: BoardModel;
  value?: number;
  residual?: number;
}

// The readout of the data at a point of a view (± their error), and of each
// model, what it leaves (not of a part alone), and its residual over the
// noise (in σ), if shown; of one model, named so
function readValues({ data, error, models, unit }: { data?: number; error?: number; models: ModelValue[]; unit: string }): ReactNode {
  return (
    <>
      {data !== undefined && <ReadValue name="data" value={data} error={error} unit={unit} />}
      {models.map(({ model, value, residual }) => (
        <span key={model.key} className="fx-bd-values">
          <ReadValue name={models.length > 1 ? model.name : 'model'} value={value} model colour={model.colour} />
          {data !== undefined && value !== undefined && !model.part && <ReadValue name="left" value={data - value} />}
          {residual !== undefined && <ReadValue name="residual" value={residual} unit="σ" />}
        </span>
      ))}
      {data === undefined && unit && <span className="fx-bd-unit">{unit}</span>}
    </>
  );
}

// What the readout of a view of maps says before the cursor is on one (of
// one model, that of the readout)
function mapHint(models: BoardModel[]): string | undefined {
  if (!hasData(models)) return 'Hover a map: the model there.';
  return models.filter((model) => !model.part).length > 1 ? 'Hover a map: the data and the models there, and what each leaves.' : undefined;
}

// The contours of a map of a model over its data: of the model over the
// errors of the data at SIGMA_LEVELS, or without errors at PEAK_LEVELS of
// its brightest (as paths in its pixels)
function modelContours(model: Float32Array | undefined, error: Float32Array | undefined, [ny, nx]: [number, number], peak: number): string[] {
  if (!model || model.length !== nx * ny) return [];
  const rows = Array.from({ length: ny }, (_, j) =>
    Array.from({ length: nx }, (_, i) => {
      const value = model[j * nx + i];
      const sigma = error?.[j * nx + i];
      return error ? (sigma && Number.isFinite(sigma) ? value / sigma : 0) : value;
    }),
  );
  const levels = error ? SIGMA_LEVELS : PEAK_LEVELS.map((level) => level * peak);
  return peak > 0 || error ? levels.map((level) => contourPath(rows, level)) : [];
}

// The key of the contours of the models on the data: the data, and each
// model in its colour, at the levels of their contours
function ContourKey({ models, errors, extra }: { models: BoardModel[]; errors: boolean; extra?: ReactNode }) {
  const levels = errors ? `${SIGMA_LEVELS.join(', ')}σ` : `${PEAK_LEVELS.map((level) => `1/${1 / level}`).join(', ')} of its brightest`;
  return (
    <p className="fx-bd-key">
      <i className="fx-bd-key-data" /> the data
      {models.map((model) => (
        <span key={model.key} className="fx-bd-key-item" style={modelColour(model.colour)}>
          <i className="fx-bd-key-model" /> {models.length > 1 ? model.name : `the model, contours at ${levels}`}
        </span>
      ))}
      {models.length > 1 && <span>· contours at {levels}</span>}
      {extra && <span>· {extra}</span>}
    </p>
  );
}

// The colours of a map of its own, by its row and those of the data
// (none: colours shared)
function ownColours(own: boolean, row: Row['kind'], colours: Colours = 'sequential'): Colours | undefined {
  if (!own) return undefined;
  return row === 'residual' ? 'zero' : colours;
}

// The ends of an axis of evenly spaced values, of a step: the edges of
// its first and last
function edgesOf(values: number[], step = 1): [number, number] {
  const half = values.length > 1 ? (values[1] - values[0]) / 2 : 0.5;
  return [(values[0] - half) * step, (values[values.length - 1] + half) * step];
}

// The ends of an axis (0: x, 1: y) of n pixels of a frame: how far they
// are from where the model measures positions (arcsec; without a frame,
// the pixels)
function skyEdges(n: number, frame: SkyFrame | null, axis: 0 | 1): [number, number] {
  const pixels = Array.from({ length: n }, (_, i) => i - (frame?.rpix[axis] ?? 0));
  return edgesOf(pixels, frame?.step[axis]);
}

// The colour bars under a grid, from the left of its maps (px): after the
// labels of its rows
const AFTER_LABELS = LABELS + 8;

function Bars({ children, indent = AFTER_LABELS }: { children: ReactNode; indent?: number }) {
  return (
    <div className="fx-bd-bars" style={{ marginLeft: indent }}>
      {children}
    </div>
  );
}

function Bar({ title, range, diverging = false, grey = false, unit }: { title: string; range: [number, number]; diverging?: boolean; grey?: boolean; unit: string }) {
  return (
    <div className="fx-bd-colour" data-grey={grey || undefined}>
      <span>{title}</span>
      <ColourBar range={range} diverging={diverging} unit={unit} horizontal />
    </div>
  );
}

// The colour bar of residuals over the noise, and of those shown so,
// beside that of the data (of a range and a unit)
function SigmaBar() {
  return <Bar title="Residuals" range={[-RESIDUAL_SIGMAS, RESIDUAL_SIGMAS]} diverging unit="σ" />;
}

function ResidualBar({ mode, data, unit }: { mode: ResidualMode; data: [number, number]; unit: string }) {
  return mode === 'sigma' ? <SigmaBar /> : <Bar title="Data − model" range={residualRange(mode, data)} diverging unit={unit} />;
}

// The label of a row of a grid (the residuals named as shown; of a model,
// what its note says, see rowNote), with a line before the rows of each
// model, of several (a part alone is with the data)
function RowHead({ row, models, data, mode, note }: { row: Row; models: BoardModel[]; data: string; mode: ResidualMode; note?: string }) {
  if (row.kind === 'data') return <RowLabel kind="data" name={data} />;
  const model = models[row.model];
  return (
    <>
      {row.kind === 'model' && models.length > 1 && !model.part && <div className="fx-bd-sep" />}
      <RowLabel kind={row.kind} name={row.kind === 'model' ? model.name : mode === 'sigma' ? 'Residual' : 'Data − model'} note={note} colour={model.colour} />
    </>
  );
}

// What a row of a grid says under its name: of a model, the reduced χ² of
// its data, or that it is a part alone; of residuals, their rms (in σ, or
// in their unit)
function rowNote(row: Row, models: BoardModel[], residuals: (Float32Array | undefined)[], mode: ResidualMode, unit: string): string | undefined {
  if (row.kind === 'model') {
    const { chi2, part } = models[row.model];
    if (part) return 'its light alone';
    return chi2 !== null ? `χ²ᵣ ${significant(chi2, 4)}` : undefined;
  }
  if (row.kind === 'residual') return rmsText(residuals, mode === 'sigma' ? null : unit);
  return undefined;
}

// The title of the bar of the colours of the data and of the models
function barTitle(models: BoardModel[]): string {
  const model = models.length > 1 ? 'models' : 'model';
  return hasData(models) ? `Data and ${model}` : upperFirst(model);
}

// What a map of a row shows, for its label
function rowWord(row: Row, models: BoardModel[]): string {
  if (row.kind === 'data') return 'The data';
  const name = models.length > 1 ? `, ${models[row.model].name}` : '';
  return row.kind === 'residual' ? `The residuals${name}` : `The model${name}`;
}

// The key of a cell of a row (its row and column)
function cellKey(row: Row, column: string | number): string {
  return `${row.kind === 'data' ? 'data' : `${row.kind}${row.model}`}:${column}`;
}

// ---------------------------------------------------------------------------
// Channels

export function ChannelsView({ models, data: dataName, size, residuals, mode, own, linked, switcher, marks, onMarks }: ViewProps) {
  const first = cubeOf(models[0].items);
  const cubes = models.map((model) => cubeOf(model.items));
  const [nx, ny, nchannels] = first.model.shape;
  const observed = models[0].observed;
  const velocities = observed.velocities ?? null;
  const frame = frameIn(models[0].observed, first.model);
  const [layout, setLayout] = useState<'side' | 'contours'>('side');
  const { every: step } = marks;
  const count = layout === 'side' ? SIDE_CHANNELS : CONTOUR_CHANNELS;
  const last = Math.max(0, nchannels - 1 - (count - 1) * step);
  // (at first, the channels about the middle of the light of the data, the
  // same of every run of a fit; without data, about those where the lines
  // of the galaxy land, or about the middle of the cube)
  const middle = observed.middle ?? nearest(velocities, subjectOf(models).observed.placement?.velocity ?? null) ?? Math.floor(nchannels / 2);
  const start = Math.min(last, Math.max(0, marks.first ?? Math.round(middle - ((count - 1) * step) / 2)));
  const channels = Array.from({ length: count }, (_, k) => start + k * step).filter((c) => c < nchannels);
  // (the data and their errors, of the first model's evaluation; of each
  // model, its model and its residuals shown)
  const [data, error, ...planes] = useChannelsOf(
    [first.data?.path ?? null, first.error?.path ?? null, ...cubes.map((cube) => cube.model.path), ...cubes.map((cube) => (residuals && layout === 'side' ? (residualOf(cube, mode)?.path ?? null) : null))],
    0,
    channels,
  );
  const model = planes.slice(0, models.length);
  const residual = planes.slice(models.length);
  const [cursor, setCursor] = useState<Cursor | null>(null);
  const range = (first.data ? data : model[0]).find((plane) => plane)?.range ?? ([0, 1] as [number, number]);
  const unit = unitText(first.model.unit);
  const velocityOf = (c: number) => (velocities ? `${short(velocities[c])} km/s` : `channel ${c}`);
  const [width, height] = mapSize(CELL[size] * (layout === 'side' ? 1 : 1.3), [nx, ny], frame);
  const rows = rowsOf(models, residuals, (m) => residualOf(cubes[m], mode) !== undefined);
  const residualRows = rows.some((row) => row.kind === 'residual');
  const shape: [number, number] = [ny, nx];
  const sky = onSky(observed, first.model);
  const axisUnit = frame ? '″' : ' px';
  const side = <SideAxis range={skyEdges(ny, frame, 1)} height={height} label="y on the sky" unit={axisUnit} />;
  const foot = <FootAxis range={skyEdges(nx, frame, 0)} width={width} label="x on the sky" unit={axisUnit} />;
  const planeOf = (row: Row, k: number) => (row.kind === 'data' ? data[k] : row.kind === 'model' ? model[row.model][k] : residual[row.model][k])?.plane.values;
  // (what is under the cursor: its channel, by its cell)
  const k = cursor ? Number(cursor.cell.split(':')[1]) : null;
  const readout =
    cursor && k !== null && channels[k] !== undefined ? (
      <>
        <span>
          {placeText(frame, cursor.x, cursor.y)} · {velocityOf(channels[k])}
        </span>
        {readValues({
          data: first.data ? at(data[k]?.plane.values, nx, cursor.x, cursor.y) : undefined,
          error: at(error[k]?.plane.values, nx, cursor.x, cursor.y),
          models: models.map((m, i) => ({
            model: m,
            value: at(model[i][k]?.plane.values, nx, cursor.x, cursor.y),
            residual: mode === 'sigma' ? at(residual[i][k]?.plane.values, nx, cursor.x, cursor.y) : undefined,
          })),
          unit,
        })}
      </>
    ) : null;
  const options = (
    <>
      <Segments
        label="How the channels are compared"
        value={layout}
        onChange={setLayout}
        items={[
          { value: 'side', label: 'Side by side' },
          ...(first.data ? [{ value: 'contours' as const, label: 'Contours on the data' }] : []),
        ]}
      />
      <span className="fx-bd-option">
        Every
        <Segments label="Every how many channels" value={String(step)} onChange={(every) => onMarks((m) => ({ ...m, every: Number(every) as Marks['every'] }))} items={['1', '3', '5'].map((value) => ({ value, label: value }))} />
        channel
      </span>
      <Pager what="channel" start={start} last={last} page={count * step} onStart={(first) => onMarks((m) => ({ ...m, first }))}>
        {velocityOf(channels[0])} … {velocityOf(channels[channels.length - 1])}
      </Pager>
    </>
  );
  if (layout === 'contours') {
    const peaks = model.map((planes) => planes.reduce((most, plane) => Math.max(most, plane?.range[1] ?? 0), 0));
    return (
      <>
        <ViewBar switcher={switcher} legend={null}>
          {options}
        </ViewBar>
        <Readout hint={mapHint(models)}>{readout}</Readout>
        <div className="fx-bd-body">
          <ContourKey models={models} errors={first.error !== undefined} />
          <div className="fx-bd-scroll">
            <div className="fx-bd-flow" style={{ gridTemplateColumns: `${BARE_AXES.side}px ${columnsOf(SIDE_CHANNELS, width)}` }}>
              {channels.map((c, i) => (
                <Fragment key={i}>
                  {i % SIDE_CHANNELS === 0 && side}
                  <div>
                    <span className="fx-bd-head-cell">{velocityOf(c)}</span>
                    <Cell
                      id={`data:${i}`}
                      group="sky"
                      values={data[i]?.plane.values}
                      shape={shape}
                      range={range}
                      own={ownColours(own, 'data')}
                      grey
                      width={width}
                      height={height}
                      lines={models.map((m, n) =>
                        modelContours(model[n][i]?.plane.values, error[i]?.plane.values, shape, peaks[n]).map((d, l) => <path key={`${n}-${l}`} className="fx-bd-contour" style={modelColour(m.colour)} d={d} />),
                      )}
                      sky={i === 0 ? sky : null}
                      cursor={cursor}
                      linked={linked}
                      onCursor={setCursor}
                      label={`The data, ${velocityOf(c)}, with the contours of the models`}
                    />
                  </div>
                </Fragment>
              ))}
              {/* (under the last row, whose maps can be fewer) */}
              <span style={{ gridColumn: 1 }} />
              {channels.slice(0, SIDE_CHANNELS).map((c) => (
                <Fragment key={c}>{foot}</Fragment>
              ))}
            </div>
          </div>
          {!own && (
            <Bars indent={BARE_AXES.side + 8}>
              <Bar title="Data" range={range} grey unit={unit} />
            </Bars>
          )}
        </div>
      </>
    );
  }
  return (
    <>
      <ViewBar switcher={switcher} legend={residualRows && !own ? mode : null}>
        {options}
      </ViewBar>
      <Readout hint={mapHint(models)}>{readout}</Readout>
      <div className="fx-bd-body">
        <div className="fx-bd-scroll">
          <div className="fx-bd-grid" style={{ gridTemplateColumns: `${LABELS}px ${BARE_AXES.side}px ${columnsOf(channels.length, width)}` }}>
            <span />
            <span />
            {channels.map((c, i) => (
              <span key={i} className="fx-bd-head-cell">
                {velocities ? short(velocities[c]) : `channel ${c}`}
                {velocities && <small>km/s</small>}
              </span>
            ))}
            {rows.map((row) => (
              <GridRow key={cellKey(row, 'row')} row={row} models={models} data={dataName} mode={mode} note={rowNote(row, models, row.kind === 'residual' ? residual[row.model].map((p) => p?.plane.values) : [], mode, unit)}>
                {side}
                {channels.map((c, i) => (
                  <Cell
                    key={i}
                    id={cellKey(row, i)}
                    group="sky"
                    values={planeOf(row, i)}
                    shape={shape}
                    range={row.kind === 'residual' ? residualRange(mode, range) : range}
                    own={ownColours(own, row.kind)}
                    diverging={row.kind === 'residual'}
                    width={width}
                    height={height}
                    sky={row === rows[0] && i === 0 ? sky : null}
                    cursor={cursor}
                    linked={linked}
                    onCursor={setCursor}
                    label={`${rowWord(row, models)}, ${velocityOf(c)}`}
                  />
                ))}
              </GridRow>
            ))}
            <span />
            <span />
            {channels.map((c) => (
              <Fragment key={c}>{foot}</Fragment>
            ))}
          </div>
        </div>
        {!own && (
          <Bars indent={AFTER_LABELS + BARE_AXES.side + 8}>
            <Bar title={barTitle(models)} range={range} unit={unit} />
            {residualRows && <ResidualBar mode={mode} data={range} unit={unit} />}
          </Bars>
        )}
      </div>
    </>
  );
}

// What goes through many (e.g. the channels of a cube) a page at a time:
// from the first shown, up to the last it can be; what it says is shown
function Pager({ what, start, last, page, onStart, children }: { what: string; start: number; last: number; page: number; onStart: (start: number) => void; children: ReactNode }) {
  return (
    <span className="fx-bd-option">
      <IconButton label={`Earlier ${what}s`} disabled={start <= 0} onClick={() => onStart(Math.max(0, start - page))}>
        ‹
      </IconButton>
      <span className="fx-bd-slider">
        <StepSlider min={0} max={last} value={start} onChange={onStart} label={`The first ${what} shown`} />
      </span>
      <IconButton label={`Later ${what}s`} disabled={start >= last} onClick={() => onStart(Math.min(last, start + page))}>
        ›
      </IconButton>
      <span className="fx-faint fx-small">{children}</span>
    </span>
  );
}

// A row of a grid: its head, then its cells
function GridRow({ row, models, data, mode, note, children }: { row: Row; models: BoardModel[]; data: string; mode: ResidualMode; note?: string; children: ReactNode }) {
  return (
    <>
      <RowHead row={row} models={models} data={data} mode={mode} note={note} />
      {children}
    </>
  );
}

// The index of the velocity nearest a velocity (none without either)
function nearest(velocities: number[] | null, velocity: number | null): number | null {
  if (!velocities || velocities.length === 0 || velocity === null) return null;
  let best = 0;
  velocities.forEach((v, i) => Math.abs(v - velocity) < Math.abs(velocities[best] - velocity) && (best = i));
  return best;
}

// ---------------------------------------------------------------------------
// PV

// A cut as shown: its key and title, the size of a step of a pixel along
// it on the sky (arcsec; none: not known), and whether the rotation of
// the models goes over it (along the major axis)
interface ShownCut {
  key: string;
  title: string;
  step: number | null;
  rotation: boolean;
}

// A cut through a cube: the slit (through a pixel, at an angle on the
// pixels, see angleOf), and how far along it it reaches either way
// (pixels; none: to the edges of the cube)
interface Cut extends ShownCut {
  pa: number;
  centre: [number, number];
  half: number | null;
}

// The diagrams of a cut: of the data and their errors, and of each model,
// its model and its residuals shown
interface CutArrays {
  data?: PVDiagram;
  error?: PVDiagram;
  models: { model?: PVDiagram; residual?: PVDiagram }[];
}

// The cuts through the cube of an observation of a view: of the data and
// their errors (of the first model's evaluation), and of every model, each
// cropped to its reach (or to the positions on the cube: the slit reaches
// its farthest corner both ways)
function useCuts(first: ItemArrays, cubes: ItemArrays[], cuts: Cut[], mode: ResidualMode): CutArrays[] {
  const arrays = [first.data, first.error, ...cubes.flatMap((cube) => [cube.model, residualOf(cube, mode)])];
  const diagrams = usePVs(cuts.flatMap((cut) => arrays.map((array) => ({ path: array?.path, pa: cut.pa, centre: cut.centre }))));
  return cuts.map((cut, c) => {
    const [data, error, ...rest] = diagrams.slice(c * arrays.length, (c + 1) * arrays.length);
    const span = cut.half !== null && rest[0] ? within(rest[0], cut.half) : onCube(rest[0]);
    const crop = (pv: PVDiagram | undefined) => (pv && span ? cropped(pv, span) : pv);
    return { data: crop(data), error: crop(error), models: cubes.map((_, m) => ({ model: crop(rest[2 * m]), residual: crop(rest[2 * m + 1]) })) };
  });
}

// (the cuts cropped, by what they are of and their positions: the same
// arrays as long as these are, so that their maps are drawn once)
const croppings = new WeakMap<PVDiagram, Map<string, PVDiagram>>();

// The positions of a cut on the cube (first and last; none if none is):
// those of a value in any channel (NaN beyond the cube)
function onCube(pv: PVDiagram | undefined): [number, number] | null {
  if (!pv) return null;
  const n = pv.positions.length;
  const on = (i: number) => pv.spectral.some((_, c) => Number.isFinite(pv.values[c * n + i]));
  let [start, end] = [0, n - 1];
  while (start < n && !on(start)) start++;
  while (end > start && !on(end)) end--;
  return start < n ? [start, end] : null;
}

// The positions of a cut within a reach of its centre (first and last)
function within(pv: PVDiagram, half: number): [number, number] | null {
  const kept = pv.positions.map((p, i) => [p, i] as const).filter(([p]) => Math.abs(p) <= half + 1e-6);
  return kept.length ? [kept[0][1], kept[kept.length - 1][1]] : null;
}

// A cut of some of its positions (first to last, inclusive; see croppings)
function cropped(pv: PVDiagram, [start, end]: [number, number]): PVDiagram {
  const n = pv.positions.length;
  const width = end - start + 1;
  if (width === n || end >= n) return pv;
  const kept = croppings.get(pv) ?? new Map<string, PVDiagram>();
  croppings.set(pv, kept);
  const key = `${start}:${end}`;
  if (!kept.has(key)) {
    const values = new Float32Array(pv.spectral.length * width);
    pv.spectral.forEach((_, c) => values.set(pv.values.subarray(c * n + start, c * n + end + 1), c * width));
    kept.set(key, { ...pv, values, positions: pv.positions.slice(start, end + 1) });
  }
  return kept.get(key)!;
}

export function PVView(props: ViewProps) {
  const { models, mode, marks, onMarks } = props;
  const first = cubeOf(models[0].items);
  const cubes = models.map((model) => cubeOf(model.items));
  const frame = frameIn(models[0].observed, first.model);
  const subject = subjectOf(models);
  const placement = subject.observed.placement;
  const centre = centrePixel(frame, placement?.centre);
  const pa = placement?.posa ?? null;
  const rings = placement?.posa_range;
  // (without its axes on the field, the cut is drawn)
  const offField = placement?.in_field === false;
  const axes = centre !== null && pa !== null && !offField;
  const drawnOnly = !axes;
  const how = drawnOnly ? 'drawn' : marks.cut;
  const drawn = marks.drawn ?? cutThrough(first.model.shape, frame, centre, pa, 1 / 3);
  const alongLine = (line: Line) => ({ pa: angleOf(line), step: frame && skyAlong(directionOf(angleOf(line), null), frame) });
  const alongAxis = (angle: number) => alongLine([[0, 0], directionOf(angle, frame)]);
  const cuts: Cut[] =
    how === 'axes'
      ? [
          { key: 'major', title: 'Major axis', ...alongAxis(pa!), centre: centre!, half: null, rotation: true },
          { key: 'minor', title: 'Minor axis', ...alongAxis(pa! + 90), centre: centre!, half: null, rotation: false },
        ]
      : [
          {
            key: 'drawn',
            title: 'Drawn cut',
            ...alongLine(drawn),
            centre: [(drawn[0][0] + drawn[1][0]) / 2, (drawn[0][1] + drawn[1][1]) / 2],
            half: Math.hypot(drawn[1][0] - drawn[0][0], drawn[1][1] - drawn[0][1]) / 2,
            rotation: false,
          },
        ];
  const arrays = useCuts(first, cubes, cuts, mode);
  return (
    <CutsGrid
      {...props}
      items={cubes}
      cuts={cuts}
      arrays={arrays}
      options={
        <span className="fx-bd-option">
          Cut
          <Segments
            label="The cuts"
            value={how}
            onChange={(cut) => onMarks((m) => ({ ...m, cut }))}
            items={[
              {
                value: 'axes',
                label: 'Major and minor axes',
                disabled: drawnOnly,
                title: offField ? 'The centre of the model is off the field' : drawnOnly ? 'The model has no centre and position angle' : undefined,
              },
              { value: 'drawn', label: 'A drawn cut' },
            ]}
          />
        </span>
      }
      locator={
        <Locator
          cube={first}
          sky={onSky(models[0].observed, first.model)}
          lines={
            how === 'axes' ? (
              <>
                <AxisLine shape={first.model.shape} frame={frame} centre={centre!} pa={pa!} dashed={false} />
                <AxisLine shape={first.model.shape} frame={frame} centre={centre!} pa={pa! + 90} dashed />
              </>
            ) : undefined
          }
          ends={how === 'drawn' ? { line: drawn, onChange: (line: Line) => onMarks((m) => ({ ...m, drawn: line })) } : undefined}
          text={how === 'axes' ? `Through the centre of ${models.length > 1 ? subject.name : 'the model'}, at its position angle (${angleText(pa!)}${rings ? `, the middle of its rings: ${angleText(rings[0])} to ${angleText(rings[1])}` : ''}); the minor axis dashed.` : 'Drag the ends of the cut.'}
          instruction={how === 'drawn'}
        />
      }
    />
  );
}

// The spectra of a slit: the data and each model along it, as a cut
export function SlitView(props: ViewProps) {
  const { models, mode } = props;
  const items = models.map((model) => model.items[0]);
  const [first] = items;
  const [positions, channels] = first.model.shape;
  const velocities = models[0].observed.velocities ?? null;
  const read = useArrays([first.data, first.error, ...items.flatMap((item) => [item.model, residualOf(item, mode)])]);
  const [data, error, ...rest] = read.map((values): PVDiagram | undefined =>
    values && {
      values,
      positions: Array.from({ length: positions }, (_, i) => i - first.model.rpix[0]),
      spectral: velocities ?? Array.from({ length: channels }, (_, c) => c),
      unit: velocities && 'km/s',
      step: first.model.step[0],
    },
  );
  return (
    <CutsGrid
      {...props}
      items={items}
      cuts={[{ key: 'slit', title: 'Along the slit', step: first.model.step[0], rotation: false }]}
      arrays={[{ data, error, models: items.map((_, m) => ({ model: rest[2 * m], residual: rest[2 * m + 1] })) }]}
      options={null}
      locator={null}
    />
  );
}

// Cuts, of the data and of the models: their diagrams (offset across,
// velocity up) side by side, or the models as contours on the data; with
// where they go, if given (see Locator), beside them
function CutsGrid({
  models,
  data: dataName,
  size,
  residuals,
  mode,
  own,
  linked,
  switcher,
  items,
  cuts,
  arrays,
  options: chooser,
  locator,
}: ViewProps & { items: ItemArrays[]; cuts: ShownCut[]; arrays: CutArrays[]; options: ReactNode; locator: ReactNode }) {
  const [first] = items;
  const [layout, setLayout] = useState<'side' | 'contours'>('side');
  const [cursor, setCursor] = useState<Cursor | null>(null);
  const options = (
    <>
      <Segments
        label="How the cuts are compared"
        value={layout}
        onChange={setLayout}
        items={[
          { value: 'side', label: 'Side by side' },
          ...(first.data ? [{ value: 'contours' as const, label: 'Contours on the data' }] : []),
        ]}
      />
      {chooser}
    </>
  );
  const base = first.data ? arrays[0]?.data : arrays[0]?.models[0]?.model;
  const range = base ? pvRange(base) : ([0, 1] as [number, number]);
  const unit = unitText(first.model.unit);
  const width = Math.round(CELL[size] * 1.8);
  const height = Math.round(width * 0.78);
  const rows = rowsOf(models, residuals, (m) => residualOf(items[m], mode) !== undefined);
  const residualRows = rows.some((row) => row.kind === 'residual');
  const placeOf = ({ step }: ShownCut, pv: PVDiagram, x: number, y: number) =>
    `${step ? `${short(pv.positions[x] * step)}″` : `${short(pv.positions[x])} px`} along · ${pv.unit ? `${short(pv.spectral[y])} ${pv.unit}` : `channel ${y}`}`;
  const diagramOf = (row: Row, cut: CutArrays) => (row.kind === 'data' ? cut.data : row.kind === 'model' ? cut.models[row.model]?.model : cut.models[row.model]?.residual);
  const hovered = cursor ? cuts.findIndex((cut) => cursor.group === cut.key) : -1;
  const shown = hovered >= 0 ? arrays[hovered] : undefined;
  const readout =
    cursor && shown && (shown.data ?? shown.models[0]?.model) ? (
      <>
        <span>
          {cuts[hovered].title}: {placeOf(cuts[hovered], (shown.data ?? shown.models[0].model)!, cursor.x, cursor.y)}
        </span>
        {readValues({
          data: first.data ? pvAt(shown.data, cursor) : undefined,
          error: pvAt(shown.error, cursor),
          models: models.map((m, i) => ({ model: m, value: pvAt(shown.models[i]?.model, cursor), residual: mode === 'sigma' ? pvAt(shown.models[i]?.residual, cursor) : undefined })),
          unit,
        })}
      </>
    ) : null;
  const shapeOf = (pv: PVDiagram | undefined): [number, number] => (pv ? [pv.spectral.length, pv.positions.length] : [1, 1]);
  // (the rotation of each model, projected, as dots over a cut along the
  // major axis, in its colour; of a part shown alone, whose axis it is, its
  // own)
  const subject = subjectOf(models);
  const turning = (subject.part ? [subject] : models).filter((m) => m.observed.rotation);
  const rotationOver = (cut: ShownCut, pv: PVDiagram | undefined) =>
    cut.rotation && pv && cut.step ? turning.map((m) => <RotationDots key={m.key} pv={pv} rotation={m.observed.rotation!} step={cut.step!} colour={m.colour} />) : null;
  // (the axes: of the cuts, offsets, each its own; of their channels, the
  // same for all)
  const foot = (cut: ShownCut, i: number, across: number) => {
    const pv = arrays[i]?.data ?? arrays[i]?.models[0]?.model;
    return pv ? <FootAxis key={cut.key} range={edgesOf(pv.positions, cut.step ?? 1)} width={across} label={`offset (${cut.step ? '″' : 'px'})`} /> : <span key={cut.key} />;
  };
  const side = (up: number) => (base ? <SideAxis range={edgesOf(base.spectral)} height={up} label={base.unit ? `velocity (${base.unit})` : 'channel'} /> : <span />);
  const key = cuts.some((cut) => cut.rotation) && turning.length > 0 ? <span className="fx-faint fx-small">Dots: the rotation of {subject.part ? subject.name : models.length > 1 ? 'each model' : 'the model'}, projected.</span> : null;
  if (layout === 'contours') {
    const big = Math.round(width * 1.3);
    const high = Math.round(big * 0.78);
    const peaks = models.map((_, m) => Math.max(0, ...arrays.map((a) => (a.models[m]?.model ? pvRange(a.models[m].model!)[1] : 0))));
    return (
      <>
        <ViewBar switcher={switcher} legend={null}>
          {options}
        </ViewBar>
        <Readout hint={mapHint(models)}>{readout}</Readout>
        <div className="fx-bd-body fx-bd-split">
          {locator}
          <div className="fx-bd-main">
            <ContourKey models={models} errors={first.error !== undefined} extra={key} />
            <div className="fx-bd-scroll">
              <div className="fx-bd-flow" style={{ gridTemplateColumns: `${AXES.side}px repeat(${cuts.length}, ${big}px)` }}>
                {side(high)}
                {cuts.map((cut, i) => (
                  <div key={cut.key}>
                    <span className="fx-bd-head-cell">{cut.title}</span>
                    <Cell
                      id={`data:${cut.key}`}
                      group={cut.key}
                      values={arrays[i]?.data?.values}
                      shape={shapeOf(arrays[i]?.data)}
                      range={range}
                      own={ownColours(own, 'data')}
                      grey
                      width={big}
                      height={high}
                      lines={
                        <>
                          {models.map((m, n) =>
                            modelContours(arrays[i]?.models[n]?.model?.values, arrays[i]?.error?.values, shapeOf(arrays[i]?.models[n]?.model), peaks[n]).map((d, l) => (
                              <path key={`${n}-${l}`} className="fx-bd-contour" style={modelColour(m.colour)} d={d} />
                            )),
                          )}
                          {rotationOver(cut, arrays[i]?.data)}
                        </>
                      }
                      cursor={cursor}
                      linked={linked}
                      onCursor={setCursor}
                      label={`The data, ${cut.title.toLowerCase()}, with the contours of the models`}
                    />
                  </div>
                ))}
                <span />
                {cuts.map((cut, i) => foot(cut, i, big))}
              </div>
            </div>
            {!own && (
              <Bars indent={AXES.side + 8}>
                <Bar title="Data" range={range} grey unit={unit} />
              </Bars>
            )}
          </div>
        </div>
      </>
    );
  }
  return (
    <>
      <ViewBar switcher={switcher} legend={residualRows && !own ? mode : null}>
        {options}
      </ViewBar>
      <Readout hint={mapHint(models)}>{readout}</Readout>
      <div className="fx-bd-body fx-bd-split">
        {locator}
        <div className="fx-bd-main">
          {key && <p className="fx-bd-key">{key}</p>}
          <div className="fx-bd-scroll">
            <div className="fx-bd-grid" style={{ gridTemplateColumns: `${LABELS}px ${AXES.side}px repeat(${cuts.length}, ${width}px)` }}>
              <span />
              <span />
              {cuts.map((cut) => (
                <span key={cut.key} className="fx-bd-head-cell">
                  {cut.title}
                </span>
              ))}
              {rows.map((row) => (
                <GridRow
                  key={cellKey(row, 'row')}
                  row={row}
                  models={models}
                  data={dataName}
                  mode={mode}
                  note={rowNote(row, models, row.kind === 'residual' ? arrays.map((a) => a.models[row.model]?.residual?.values) : [], mode, unit)}
                >
                  {side(height)}
                  {cuts.map((cut, i) => (
                    <Cell
                      key={cut.key}
                      id={cellKey(row, cut.key)}
                      group={cut.key}
                      values={arrays[i] ? diagramOf(row, arrays[i])?.values : undefined}
                      shape={shapeOf(arrays[i] ? diagramOf(row, arrays[i]) : undefined)}
                      range={row.kind === 'residual' ? residualRange(mode, range) : range}
                      own={ownColours(own, row.kind)}
                      diverging={row.kind === 'residual'}
                      width={width}
                      height={height}
                      lines={row === rows[0] && arrays[i] ? rotationOver(cut, diagramOf(row, arrays[i])) : undefined}
                      cursor={cursor}
                      linked={linked}
                      onCursor={setCursor}
                      label={`${rowWord(row, models)}, ${cut.title.toLowerCase()}`}
                    />
                  ))}
                </GridRow>
              ))}
              <span />
              <span />
              {cuts.map((cut, i) => foot(cut, i, width))}
            </div>
          </div>
          {!own && (
            <Bars indent={AFTER_LABELS + AXES.side + 8}>
              <Bar title={barTitle(models)} range={range} unit={unit} />
              {residualRows && <ResidualBar mode={mode} data={range} unit={unit} />}
            </Bars>
          )}
        </div>
      </div>
    </>
  );
}

// The range of the colours of a cut: from its median (of the noise) to
// its brightest, as of a cube (see the server's cube_range)
function pvRange(pv: PVDiagram): [number, number] {
  const sorted = Array.from(pv.values.filter(Number.isFinite)).sort((a, b) => a - b);
  if (sorted.length === 0) return [0, 1];
  const low = sorted[Math.floor(0.5 * (sorted.length - 1))];
  const high = sorted[Math.floor(0.999 * (sorted.length - 1))];
  return high > low ? [low, high] : [low, low + 1];
}

// A value of a cut under the cursor
function pvAt(pv: PVDiagram | undefined, cursor: Cursor): number | undefined {
  return pv?.values[cursor.y * pv.positions.length + cursor.x];
}

// The rotation of a model along its major axis, projected on the line of
// sight (see the server's Rotation), as dots over a cut along that axis,
// in its colour: at its positions (arcsec, over the size of a pixel, step)
// and velocities, in the pixels of the cut (those on it)
function RotationDots({ pv, rotation, step, colour }: { pv: PVDiagram; rotation: { positions: number[]; velocities: number[] }; step: number; colour: string | null }) {
  const [npositions, nchannels] = [pv.positions.length, pv.spectral.length];
  if (npositions < 2 || nchannels < 2) return null;
  const [p0, dp] = [pv.positions[0], pv.positions[1] - pv.positions[0]];
  const [v0, dv] = [pv.spectral[0], pv.spectral[1] - pv.spectral[0]];
  const points = rotation.positions
    .map((position, i) => [(position / step - p0) / dp, (rotation.velocities[i] - v0) / dv] as const)
    .filter(([column, channel]) => column >= 0 && column <= npositions - 1 && channel >= 0 && channel <= nchannels - 1);
  // (each a round dot of a size on the screen: a line of no length, its
  // ends round, as wide as the dot)
  const d = points.map(([column, channel]) => `M${(column + 0.5).toFixed(2)} ${(nchannels - channel - 0.5).toFixed(2)}h0`).join('');
  return (
    <g style={modelColour(colour)}>
      <path className="fx-bd-dots-halo" d={d} />
      <path className="fx-bd-dots" d={d} />
    </g>
  );
}

// An axis through a pixel of a map at a position angle, across the map
function AxisLine({ shape: [nx, ny], frame, centre, pa, dashed }: { shape: number[]; frame: SkyFrame | null; centre: [number, number]; pa: number; dashed: boolean }) {
  const reach = Math.hypot(nx, ny);
  const [dx, dy] = directionOf(pa, frame);
  const [x0, y0, x1, y1] = [centre[0] - reach * dx, centre[1] - reach * dy, centre[0] + reach * dx, centre[1] + reach * dy];
  return <OverLine dashed={dashed} x1={x0 + 0.5} y1={ny - y0 - 0.5} x2={x1 + 0.5} y2={ny - y1 - 0.5} />;
}

// A map beside the plots of a view (where its cuts go, where its spectra
// are pinned): the light of the data (of the model, without data), with
// its marks of the sky, lines over it, a cut whose ends a drag moves, or
// pins a click puts and takes off, and what it says under it (what it
// shows, or what to do with it, which its pictures leave out)
function Locator({
  cube,
  sky,
  lines,
  ends,
  pins,
  text,
  instruction = false,
}: {
  cube: ItemArrays;
  sky: OnSky | null;
  lines?: ReactNode;
  ends?: { line: Line; onChange: (line: Line) => void };
  pins?: { pixels: Pixel[]; onChange: (pixels: Pixel[]) => void };
  text: string;
  instruction?: boolean;
}) {
  const source = cube.data ?? cube.model;
  const [moments] = useMomentsOf([{ path: source.path, snr: cube.data ? SNR : 0, data: null, error: cube.error?.path ?? null }]);
  const flux = moments.data?.find((array) => array.info.name === 'flux');
  const [nx, ny] = source.shape;
  const range = flux ? robustRange(flux.values, 'sequential') : ([0, 1] as [number, number]);
  const [width, height] = mapSize(LOCATOR, [nx, ny], frameOf(source.step, source.rpix));
  // (a click near a pin takes it off; else it pins the pixel, the first
  // pin giving way past the most)
  const pick = (x: number, y: number) => {
    if (!pins) return;
    const near = pins.pixels.findIndex(([px, py]) => Math.hypot(((px - x) * width) / nx, ((py - y) * height) / ny) <= PIN_REACH);
    if (near >= 0) pins.onChange(pins.pixels.filter((_, i) => i !== near));
    else pins.onChange([...pins.pixels, [x, y] as Pixel].slice(-MOST_PINS));
  };
  return (
    <div className="fx-bd-locator" style={{ width }}>
      <Cell
        id="locator"
        group="locator"
        values={flux?.values}
        shape={[ny, nx]}
        range={range}
        width={width}
        height={height}
        lines={
          <>
            {lines}
            {pins && <path className="fx-bd-pins" d={pins.pixels.map(([x, y]) => `M${x + 0.5} ${ny - y - 0.5}h0`).join('')} />}
          </>
        }
        sky={sky}
        cursor={null}
        linked={false}
        onCursor={() => {}}
        onPick={pins ? pick : undefined}
        label={pins ? 'The light of the data: a click pins the spectrum of a pixel' : 'Where the cuts go, over the light of the data'}
      >
        {ends && <CutEnds shape={[ny, nx]} line={ends.line} onChange={ends.onChange} label="The cut" />}
        {pins?.pixels.map(([x, y], i) => (
          <span key={i} className="fx-bd-pin-label" style={{ left: `${((x + 1.6) / nx) * 100}%`, top: `${((ny - y - 2.2) / ny) * 100}%` }}>
            {i + 1}
          </span>
        ))}
      </Cell>
      <span className="fx-faint fx-small" data-export={instruction ? 'skip' : undefined}>
        {text}
      </span>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Spectra

// The key of the plots of profiles: the data (± σ), and each model in its
// colour
function ProfileKey({ models, errors, dots = false }: { models: BoardModel[]; errors: boolean; dots?: boolean }) {
  return (
    <span className="fx-bd-plot-key">
      <i className={dots ? 'fx-bd-key-dot' : 'fx-bd-key-line'} /> data{errors ? ' ± σ' : ''}
      {models.map((model) => (
        <span key={model.key} className="fx-bd-key-item" style={modelColour(model.colour)}>
          <i className="fx-bd-key-model" /> {models.length > 1 ? model.name : model.name.toLowerCase()}
        </span>
      ))}
    </span>
  );
}

export function SpectraView({ models, residuals, switcher, marks, onMarks }: ViewProps) {
  const first = cubeOf(models[0].items);
  const cubes = models.map((model) => cubeOf(model.items));
  const frame = frameIn(models[0].observed, first.model);
  const profiles = useProfilesOf(
    first.data?.path,
    cubes.map((cube) => cube.model.path),
    first.error?.path,
    SNR,
  );
  const pins = marks.pins;
  // (of each pin: the spectra of the data, their errors, and each model)
  const per = 2 + cubes.length;
  const spectra = useSpectra(pins.flatMap((pin) => [first.data, first.error, ...cubes.map((cube) => cube.model)].map((array) => ({ path: array?.path, pixel: pin }))));
  const [hover, setHover] = useState<PlotHover | null>(null);
  if (!first.data) {
    return (
      <>
        <ViewBar switcher={switcher} legend={null} />
        <p className="fx-bd-empty">No profile: the observation has no data.</p>
      </>
    );
  }
  const whole = profiles[0]?.data;
  const failed = profiles.find((profile) => profile.error)?.error ?? null;
  const spectral = whole?.spectral ?? models[0].observed.velocities ?? null;
  const spectralUnit = unitText(whole?.unit ?? 'km/s');
  const unit = unitText(first.model.unit);
  const plots: Plot[] = [];
  if (whole && profiles.every((profile) => profile.data)) {
    plots.push({
      key: 'whole',
      title: 'Whole galaxy',
      note: whole.npixels === 0 ? `no signal above ${SNR}σ in the data` : `over the ${whole.npixels} pixels of the data's signal`,
      data: whole.data,
      error: whole.error,
      models: profiles.map((profile, m) => ({ model: models[m], values: profile.data!.model })),
      unit: `${unit}, summed`,
      axis: unit ? `sum (${unit})` : 'sum',
    });
  }
  pins.forEach(([x, y], i) => {
    const [data, error, ...rest] = spectra.slice(i * per, (i + 1) * per);
    if (data && rest.every(Boolean)) {
      plots.push({
        key: `pin ${i}`,
        title: `Pin ${i + 1}`,
        note: placeText(frame, x, y),
        data: data.values,
        error: error?.values ?? null,
        models: rest.map((s, m) => ({ model: models[m], values: s!.values })),
        unit,
        axis: unit,
      });
    }
  });
  const axis = { values: spectral, unit: spectralUnit };
  return (
    <>
      <ViewBar switcher={switcher} legend={null}>
        <span className="fx-faint fx-small">The global profile, and the spectra at the pins.</span>
      </ViewBar>
      <Readout hint={PLOT_HINT}>{plotValues(plots, axis, hover)}</Readout>
      <div className="fx-bd-body fx-bd-split">
        <Locator
          cube={first}
          sky={onSky(models[0].observed, first.model)}
          pins={{ pixels: pins, onChange: (pixels) => onMarks((m) => ({ ...m, pins: pixels })) }}
          text={`Click the map to pin a spectrum (up to ${MOST_PINS}); click a pin to take it off.`}
          instruction
        />
        <div className="fx-bd-main">
          <p className="fx-bd-key">
            <ProfileKey models={models} errors={first.error !== undefined} />
          </p>
          {failed ? (
            <p className="error">{failed.message}</p>
          ) : plots.length === 0 ? (
            <div className="gx-map-wait fx-bd-plot-wait" />
          ) : (
            <Plots plots={plots} axis={axis} residuals={residuals} hover={hover} onHover={setHover} />
          )}
        </div>
      </div>
    </>
  );
}

// The spectra of the regions of an observation: a plot of each, some at a
// time if they are many
export function RegionsView({ models, residuals, switcher }: ViewProps) {
  const items = models.map((model) => model.items[0]);
  const [first] = items;
  const [nregions, nchannels] = first.model.shape;
  const unit = unitText(first.model.unit);
  const read = useArrays([first.data, first.error, ...items.map((item) => item.model)]);
  const [hover, setHover] = useState<PlotHover | null>(null);
  const [chosen, setChosen] = useState(0);
  const last = Math.max(0, nregions - MOST_REGIONS);
  const start = Math.min(last, chosen);
  const shown = Array.from({ length: Math.min(nregions, MOST_REGIONS) }, (_, k) => start + k);
  const spectrumOf = (values: Float32Array | undefined, region: number) =>
    Array.from({ length: nchannels }, (_, c) => at(values, nregions, region, c) ?? NaN).map((value) => (Number.isFinite(value) ? value : null));
  const plots = shown.map((region): Plot => {
    const [data, error, ...rest] = read.map((values) => spectrumOf(values, region));
    return {
      key: `region ${region}`,
      title: `Region ${region + 1}`,
      note: '',
      data,
      error: first.error ? error : null,
      models: rest.map((values, m) => ({ model: models[m], values })),
      unit,
      axis: unit,
    };
  });
  const axis = { values: models[0].observed.velocities ?? null, unit: 'km/s' };
  return (
    <>
      <ViewBar switcher={switcher} legend={null}>
        {last > 0 && (
          <Pager what="region" start={start} last={last} page={MOST_REGIONS} onStart={setChosen}>
            {shown[0] + 1} … {shown[shown.length - 1] + 1} of {nregions}
          </Pager>
        )}
      </ViewBar>
      <Readout hint={PLOT_HINT}>{plotValues(plots, axis, hover)}</Readout>
      <div className="fx-bd-body">
        <p className="fx-bd-key">
          <ProfileKey models={models} errors={first.error !== undefined} />
        </p>
        <Plots plots={plots} axis={axis} residuals={residuals} hover={hover} onHover={setHover} />
      </div>
    </>
  );
}

// The values of a model in a plot (null: none there)
interface ModelLine {
  model: BoardModel;
  values: (number | null)[];
}

// A plot of spectra (see ProfilePlot): its key, its title and a note after
// it, the data, their errors and each model in every channel, their unit
// as the readout says it, and what its axis says
interface Plot {
  key: string;
  title: string;
  note: string;
  data: (number | null)[];
  error: (number | null)[] | null;
  models: ModelLine[];
  unit: string;
  axis: string;
}

// The channels of plots: their velocities (none: not known), in a unit
interface PlotAxis {
  values: number[] | null;
  unit: string;
}

// The channel under the pointer, and the plot it is of
interface PlotHover {
  plot: string;
  channel: number;
}

const PLOT_HINT = 'Hover a plot: the data and the models in a channel, and what they leave.';

// The readout of the channel under the pointer
function plotValues(plots: Plot[], axis: PlotAxis, hover: PlotHover | null): ReactNode | null {
  const plot = plots.find(({ key }) => key === hover?.plot);
  if (!hover || !plot) return null;
  const { channel } = hover;
  return (
    <>
      <span>
        {plot.title} · {axis.values ? `${short(axis.values[channel])} ${axis.unit}` : `channel ${channel}`}
      </span>
      {readValues({
        data: plot.data[channel] ?? undefined,
        error: plot.error?.[channel] ?? undefined,
        models: plot.models.map(({ model, values }) => ({ model, value: values[channel] ?? undefined })),
        unit: plot.unit,
      })}
    </>
  );
}

// Plots of spectra, each in its card
function Plots({ plots, axis, residuals, hover, onHover }: { plots: Plot[]; axis: PlotAxis; residuals: boolean; hover: PlotHover | null; onHover: (hover: PlotHover | null) => void }) {
  return (
    <div className="fx-bd-plots">
      {plots.map((plot) => (
        <div key={plot.key} className="fx-bd-plotcard">
          <h3>
            {plot.title} <small>{plot.note}</small>
          </h3>
          <ProfilePlot
            x={axis.values ?? plot.data.map((_, i) => i)}
            data={plot.data}
            error={plot.error}
            models={plot.models}
            residuals={residuals}
            xLabel={axis.values ? `velocity (${axis.unit})` : 'channel'}
            yLabel={plot.axis}
            hover={hover?.plot === plot.key ? hover.channel : null}
            onHover={(channel) => onHover(channel === null ? null : { plot: plot.key, channel })}
          />
        </div>
      ))}
    </div>
  );
}

// The size of a plot of a profile (px: as wide as its place, at least
// that wide; its text the size of the page's), its margins, and the share
// of its height of the residuals
const PLOT = { width: 320, height: 280, left: 64, right: 14, top: 12, bottom: 40, residual: 0.28, gap: 10 };

// A profile: the data as steps (each channel a bin) with a band of ± their
// error, or as dots with bars of ± their error (each a point, e.g. a pixel
// along a cut), each model as a line in its colour, and under them, if
// asked, a strip of the data minus each model (not of a part alone), about
// 0; the point under the pointer marked
function ProfilePlot({
  x,
  data,
  error,
  models,
  dots = false,
  residuals,
  xLabel,
  yLabel,
  hover,
  onHover,
}: {
  x: number[];
  data: (number | null)[];
  error: (number | null)[] | null;
  models: ModelLine[];
  dots?: boolean;
  residuals: boolean;
  xLabel: string;
  yLabel: string;
  hover: number | null;
  onHover: (point: number | null) => void;
}) {
  const { ref, width: placed } = useElementSize();
  const W = Math.max(PLOT.width, Math.round(placed));
  const { height: H, left: L, right: R, top: T, bottom: B } = PLOT;
  const inner = H - T - B;
  const mainH = residuals ? inner * (1 - PLOT.residual) - PLOT.gap : inner;
  const values = [
    ...data,
    ...models.flatMap((model) => model.values),
    ...data.map((d, i) => (d !== null && error?.[i] != null ? d + error[i]! : null)),
    ...data.map((d, i) => (d !== null && error?.[i] != null ? d - error[i]! : null)),
  ].filter((v): v is number => v !== null && Number.isFinite(v));
  let [low, high] = values.length ? [Math.min(...values), Math.max(...values)] : [0, 1];
  const pad = (high - low) * 0.08 || 1;
  [low, high] = [low - pad, high + pad];
  const [x0, x1] = [Math.min(...x), Math.max(...x)];
  const X = (v: number) => L + ((v - x0) / (x1 - x0 || 1)) * (W - L - R);
  const Y = (v: number) => T + mainH - ((v - low) / (high - low)) * mainH;
  const half = x.length > 1 ? Math.abs(x[1] - x[0]) / 2 : 0.5;
  const steps = data
    .map((d, i) => (d === null ? '' : `${i && data[i - 1] !== null ? 'L' : 'M'}${X(x[i] - Math.sign(x1 - x0 || 1) * half).toFixed(1)},${Y(d).toFixed(1)}L${X(x[i] + Math.sign(x1 - x0 || 1) * half).toFixed(1)},${Y(d).toFixed(1)}`))
    .join('');
  const band = error
    ? (() => {
        const kept = data.map((d, i) => [i, d, error[i]] as const).filter(([, d, e]) => d !== null && e !== null);
        const upper = kept.map(([i, d, e]) => `${X(x[i]).toFixed(1)},${Y(d! + e!).toFixed(1)}`);
        const lower = kept.map(([i, d, e]) => `${X(x[i]).toFixed(1)},${Y(d! - e!).toFixed(1)}`).reverse();
        return [...upper, ...lower].join(' ');
      })()
    : '';
  const line = (vs: (number | null)[], y: (v: number) => number) => vs.map((v, i) => (v === null ? '' : `${i && vs[i - 1] !== null ? 'L' : 'M'}${X(x[i]).toFixed(1)},${y(v).toFixed(1)}`)).join('');
  const lefts = models
    .filter(({ model }) => !model.part)
    .map(({ model, values }) => ({ model, values: data.map((d, i) => (d !== null && values[i] !== null ? d - values[i]! : null)) }));
  const leftValues = lefts.flatMap((left) => left.values).filter((v): v is number => v !== null);
  const most = Math.max(1e-30, ...leftValues.map(Math.abs)) * 1.1;
  const top = T + mainH + PLOT.gap;
  const resH = inner - mainH - PLOT.gap;
  const RY = (v: number) => top + resH / 2 - (v / most) * (resH / 2);
  const yTicks = ticks(low, high, 4);
  const xTicks = ticks(x0, x1, 6);
  const pointAt = (clientX: number, box: DOMRect) => {
    const v = x0 + ((((clientX - box.left) / box.width) * W - L) / (W - L - R)) * (x1 - x0);
    let best = 0;
    x.forEach((each, i) => Math.abs(each - v) < Math.abs(x[best] - v) && (best = i));
    return best;
  };
  return (
    <div ref={ref} className="fx-bd-plot-place">
      <svg
        className="fx-bd-plot"
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`${yLabel} against ${xLabel}`}
        onPointerMove={(event) => onHover(pointAt(event.clientX, event.currentTarget.getBoundingClientRect()))}
        onPointerLeave={() => onHover(null)}
      >
        {yTicks.map((t) => (
          <g key={t}>
            <line className="fx-bd-grid-line" x1={L} x2={W - R} y1={Y(t)} y2={Y(t)} />
            <text x={L - 8} y={Y(t) + 4} textAnchor="end">
              {short(t)}
            </text>
          </g>
        ))}
        <text x={14} y={T + mainH / 2} transform={`rotate(-90 14 ${T + mainH / 2})`} textAnchor="middle">
          {yLabel}
        </text>
        {!dots && band && <polygon className="fx-bd-band" points={band} />}
        {!dots && <path className="fx-bd-steps" d={steps} />}
        {dots &&
          data.map((d, i) =>
            d === null || !Number.isFinite(d) ? null : (
              <g key={i}>
                {error?.[i] != null && Number.isFinite(error[i]!) && <line className="fx-bd-error-bar" x1={X(x[i])} x2={X(x[i])} y1={Y(d - error[i]!)} y2={Y(d + error[i]!)} />}
                <circle className="fx-bd-dot" cx={X(x[i])} cy={Y(d)} r={2.4} />
              </g>
            ),
          )}
        {models.map(({ model, values }) => (
          <path key={model.key} className="fx-bd-model-line" style={modelColour(model.colour)} d={line(values, Y)} />
        ))}
        {residuals && (
          <g>
            <rect className="fx-bd-strip" x={L} y={top} width={W - L - R} height={resH} />
            <line className="fx-bd-zero" x1={L} x2={W - R} y1={RY(0)} y2={RY(0)} />
            <text x={L - 8} y={RY(0) + 4} textAnchor="end">
              0
            </text>
            {leftValues.length > 0 && (
              <text x={L - 8} y={top + 10} textAnchor="end">
                {short(most)}
              </text>
            )}
            <text x={W - R - 4} y={top + 12} textAnchor="end">
              data − model
            </text>
            {lefts.map(({ model, values }) => (
              <path key={model.key} className="fx-bd-model-line fx-bd-thin" style={modelColour(model.colour)} d={line(values, RY)} />
            ))}
          </g>
        )}
        {hover !== null && x[hover] !== undefined && <line className="fx-bd-hover" x1={X(x[hover])} x2={X(x[hover])} y1={T} y2={T + inner} />}
        {xTicks.map((t) => (
          <text key={t} x={X(t)} y={H - 20} textAnchor="middle">
            {short(t)}
          </text>
        ))}
        <text x={(L + W - R) / 2} y={H - 4} textAnchor="middle">
          {xLabel}
        </text>
      </svg>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Moments and maps

// The maps of a model of a column: its model, and its residuals over the
// noise (none of moments) and the data minus it
interface ModelMaps {
  model?: Float32Array;
  residual?: Float32Array;
  difference?: Float32Array;
}

// A column of maps: its title, its unit, whether it is of velocities (its
// colours then diverge about the systemic one, see middleOf), the data and
// their errors, and the maps of each model
interface MapColumn {
  key: string;
  title: string;
  unit: string;
  velocity: boolean;
  data?: Float32Array;
  error?: Float32Array;
  models: ModelMaps[];
}

// The colours of a map of velocities: about the systemic velocity of a
// model, or, if they are not about it (e.g. at starts far from the data),
// about their median
function middleOf(values: Float32Array, model: BoardModel): Colours {
  const vsys = model.observed.placement?.velocity ?? null;
  const [low, high] = robustRange(values, 'sequential');
  const width = high - low;
  return vsys !== null && vsys > low - width && vsys < high + width ? vsys : 'median';
}

// The moments of a cube, for the eye only: of the data, of their signal,
// and of each model, where the data or it has signal (see
// model_moments_of of the server)
const MOMENTS = [
  { key: 'flux', title: 'Intensity' },
  { key: 'velocity', title: 'Velocity' },
  { key: 'dispersion', title: 'Dispersion' },
] as const;

export function MomentsView(props: ViewProps) {
  // (of the lines of the model of the most; a model without the line
  // chosen has no moments)
  const lined = props.models.reduce((most, model) => (model.observed.lines.length > most.observed.lines.length ? model : most));
  const { lines } = lined.observed;
  const line = lineShown(lines, props.marks.line);
  const first = cubeOf(lined.items);
  const [data, ...models] = useMomentsOf(
    [
      { path: first.data?.path, snr: SNR, data: null, error: first.error?.path ?? null },
      ...props.models.map((model) => ({
        path: line === null || model.observed.lines.includes(line) ? cubeOf(model.items).model.path : undefined,
        snr: first.data ? SNR : 0,
        data: first.data?.path ?? null,
        error: first.error?.path ?? null,
      })),
    ],
    line,
  );
  const columns = partsWhereLit(props.models, 'flux', MOMENTS.map(({ key, title }): MapColumn => {
    const d = data.data?.find((array) => array.info.name === key)?.values;
    return {
      key,
      title,
      velocity: key === 'velocity',
      unit: mapUnit(key, first.model.unit || null),
      data: d,
      models: models.map((model, i) => {
        const m = model.data?.find((array) => array.info.name === key)?.values;
        return { model: m, difference: d && m && !props.models[i].part ? differenceOf(d, m) : undefined };
      }),
    };
  }));
  const error = data.error ?? models.find((model) => model.error)?.error;
  return (
    <MapGrid
      {...props}
      cube={first}
      columns={columns}
      error={error?.message ?? null}
      options={
        <>
          <LinePick lines={lines} chosen={line} onChoose={(chosen) => props.onMarks((m) => ({ ...m, line: chosen }))} />
          {first.data && <span className="fx-faint fx-small">Where the data or the model has signal. Blank: the model is fainter than the noise.</span>}
        </>
      }
      note={first.data ? `For the eye: the fit compares the cube, channel by channel. Their residuals are the data minus the model${props.models.filter((model) => !model.part).length > 1 ? 's' : ''}.` : null}
    />
  );
}

// The data minus a model, of maps of one size (none of others), kept with
// them: the same array as long as they are, so that its map is drawn once
const differences = new WeakMap<Float32Array, WeakMap<Float32Array, Float32Array>>();

function differenceOf(data: Float32Array, model: Float32Array): Float32Array | undefined {
  if (data.length !== model.length) return undefined;
  const kept = differences.get(data) ?? new WeakMap<Float32Array, Float32Array>();
  differences.set(data, kept);
  if (!kept.has(model)) kept.set(model, data.map((v, i) => v - model[i]));
  return kept.get(model);
}

// The least share of the light of the model, in a pixel, of a part of it
// alone whose velocities are shown there
const PART_SHARE = 0.01;

// The columns of maps of models (their light, of a key, and others) with
// the others of a part alone blank where it has next to none of the light
// (its velocities there are of a tail too faint to matter)
function partsWhereLit(models: BoardModel[], light: string, columns: MapColumn[]): MapColumn[] {
  const lit = columns.find((column) => column.key === light)?.models;
  const whole = lit?.[0].model;
  if (!lit || !whole || !models.some((model) => model.part)) return columns;
  return columns.map((column) =>
    column.key === light ? column : { ...column, models: column.models.map((maps, m) => (models[m].part && maps.model && lit[m].model ? { model: whereLit(maps.model, lit[m].model, whole) } : maps)) },
  );
}

// A map where a light is at least PART_SHARE of a whole (NaN elsewhere),
// kept with it, as the differences are
const lits = new WeakMap<Float32Array, { whole: Float32Array; values: Float32Array }>();

function whereLit(values: Float32Array, light: Float32Array, whole: Float32Array): Float32Array {
  const kept = lits.get(values);
  if (kept?.whole === whole) return kept.values;
  const blanked = values.map((v, i) => (light[i] >= PART_SHARE * whole[i] ? v : NaN));
  lits.set(values, { whole, values: blanked });
  return blanked;
}

// The values of arrays of one channel, in their order (undefined until
// read, and of none)
function useArrays(arrays: (ObservedArray | undefined)[]): (Float32Array | undefined)[] {
  const given = arrays.filter((array) => array !== undefined);
  const values = useMaps(given.map(({ path }) => ({ path, hdu: 0 })));
  return arrays.map((array) => array && values[given.indexOf(array)]);
}

export function MapsView(props: ViewProps) {
  const { models, marks, onMarks } = props;
  const first = models[0];
  const maps = first.items.filter((item) => item.model.shape[2] === 1);
  // (the items of each model, by their names)
  const itemsOf = models.map((model) => new Map(model.items.map((item) => [item.item, item])));
  const arrays = maps.flatMap((item) => [item.data, item.error, ...itemsOf.flatMap((items) => [items.get(item.item)?.model, items.get(item.item)?.residual, items.get(item.item)?.difference])]);
  const values = useArrays(arrays);
  const of = (array: ObservedArray | undefined) => values[arrays.indexOf(array)];
  const read = maps.map(
    (item): MapColumn => ({
      key: item.item,
      title: MAP_TITLES[item.item] ?? item.item,
      unit: unitText(item.model.unit),
      velocity: item.item === 'moment1',
      data: of(item.data),
      error: of(item.error),
      models: itemsOf.map((items) => {
        const own = items.get(item.item);
        return { model: of(own?.model), residual: of(own?.residual), difference: of(own?.difference) };
      }),
    }),
  );
  const columns = partsWhereLit(models, 'moment0', read);
  const shape = (maps[0] ?? first.items[0]).model.shape;
  const frame = frameIn(models[0].observed, maps[0]?.model);
  // (the cut across the maps: as dragged, or at first along the major axis
  // of the model they are about, through its centre)
  const placement = subjectOf(models).observed.placement;
  const across = marks.across ?? cutThrough(shape, frame, centrePixel(frame, placement?.centre), placement?.posa ?? null, 0.45);
  const setAcross = (line: Line) => onMarks((m) => ({ ...m, across: line }));
  return (
    <MapGrid
      {...props}
      cube={maps[0] ?? first.items[0]}
      columns={columns}
      error={null}
      options={null}
      note={null}
      over={<CutEnds shape={[shape[1], shape[0]]} line={across} onChange={setAcross} label="The cut across the maps" />}
      below={columns.length > 0 && <CutCard columns={columns} models={models} shape={shape} frame={frame} line={across} residuals={props.residuals} />}
    />
  );
}

// The pixels of a map of a shape (nx, ny) along a cut, the nearest of
// every step of a pixel along it from its first end, each with its
// distance from the middle of the cut (pixels)
function alongCut([nx, ny]: number[], [[x0, y0], [x1, y1]]: Line): { t: number; x: number; y: number }[] {
  const length = Math.hypot(x1 - x0, y1 - y0);
  const steps = Math.max(1, Math.round(length));
  return Array.from({ length: steps + 1 }, (_, k) => k / steps)
    .map((f) => ({ t: (f - 0.5) * length, x: Math.round(x0 + f * (x1 - x0)), y: Math.round(y0 + f * (y1 - y0)) }))
    .filter(({ x, y }) => x >= 0 && y >= 0 && x < nx && y < ny);
}

// The maps along their cut: every pixel (the nearest) from its first end
// to its second, the data ± their errors as dots and each model as a line
// in its colour, of the map chosen (the velocity, if any)
function CutCard({ columns, models, shape: [nx, ny], frame, line, residuals }: { columns: MapColumn[]; models: BoardModel[]; shape: number[]; frame: SkyFrame | null; line: Line; residuals: boolean }) {
  const [chosen, setChosen] = useState<string | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const column = columns.find((c) => c.key === chosen) ?? columns.find((c) => c.velocity) ?? columns[0];
  const points = alongCut([nx, ny], line);
  const step = skyAlong(directionOf(angleOf(line), null), frame);
  const offsets = points.map(({ t }) => t * step);
  const along = (values: Float32Array | undefined) => points.map(({ x, y }) => (values && Number.isFinite(values[y * nx + x]) ? values[y * nx + x] : null));
  const data = along(column.data);
  const error = column.error ? along(column.error) : null;
  const lines = column.models.map((maps, m): ModelLine => ({ model: models[m], values: along(maps.model) }));
  const unit = frame ? '″' : 'px';
  return (
    <div className="fx-bd-plotcard fx-bd-cut">
      <h3>
        Along the cut
        <span data-export="skip">
          <Segments label="The map along the cut" value={column.key} onChange={setChosen} items={columns.map((c) => ({ value: c.key, label: c.title }))} small />
        </span>
        <small data-export="skip">drag its ends on any map</small>
        <ProfileKey models={models} errors={error !== null} dots />
      </h3>
      <p className="fx-bd-cut-read" data-export="skip">
        {hover !== null && points[hover] ? (
          <>
            <span>
              {short(offsets[hover])}
              {unit} along · {placeText(frame, points[hover].x, points[hover].y)}
            </span>
            {readValues({
              data: data[hover] ?? undefined,
              error: error?.[hover] ?? undefined,
              models: lines.map(({ model, values }) => ({ model, value: values[hover] ?? undefined })),
              unit: column.unit,
            })}
          </>
        ) : (
          <span>Hover the plot: the data and the models at a pixel along the cut.</span>
        )}
      </p>
      <ProfilePlot
        x={offsets}
        data={data}
        error={error}
        models={lines}
        dots
        residuals={residuals}
        xLabel={`offset along the cut (${unit})`}
        yLabel={`${column.title.toLowerCase()}${column.unit ? ` (${column.unit})` : ''}`}
        hover={hover}
        onHover={setHover}
      />
    </div>
  );
}

// The titles of the maps of moment maps and images, by their items
const MAP_TITLES: Record<string, string> = { moment0: 'Intensity', moment1: 'Velocity', moment2: 'Dispersion', brightness: 'Light' };

// A grid of maps: a column for each, rows the data, then of each model its
// model and its residuals (over the noise, on the scale of the board, if
// the maps have them and the board shows them so; else the data minus the
// model, about 0, on half the range of the data), what goes over each map
// (e.g. the ends of a cut), and under the grid, its colour bars and what
// else (e.g. a plot along the cut)
function MapGrid({
  models,
  data: dataName,
  size,
  residuals,
  mode,
  own,
  linked,
  switcher,
  cube,
  columns,
  error,
  options,
  note,
  over = null,
  below = null,
}: ViewProps & { cube: ItemArrays; columns: MapColumn[]; error: string | null; options: ReactNode; note: string | null; over?: ReactNode; below?: ReactNode }) {
  const [cursor, setCursor] = useState<Cursor | null>(null);
  const [nx, ny] = cube.model.shape;
  const frame = frameIn(models[0].observed, cube.model);
  const [width, height] = mapSize(CELL[size] * 1.45, [nx, ny], frame);
  // (the residuals as shown: over the noise, if the maps have them)
  const shown: ResidualMode = mode === 'sigma' && columns.some((column) => column.models.some((maps) => maps.residual)) ? 'sigma' : 'difference';
  const residualMap = (maps: ModelMaps | undefined) => (shown === 'sigma' ? maps?.residual : maps?.difference);
  const rows = rowsOf(models, residuals, (m) => columns.some((column) => residualMap(column.models[m])));
  const colours = columns.map((column): Colours => {
    const base = column.data ?? column.models[0]?.model;
    return !column.velocity ? 'sequential' : base ? middleOf(base, subjectOf(models)) : 'median';
  });
  const ranges = columns.map((column, i) => {
    const base = column.data ?? column.models[0]?.model;
    return base ? robustRange(base, colours[i]) : ([0, 1] as [number, number]);
  });
  const sky = onSky(models[0].observed, cube.model);
  const mapOf = (row: Row, column: MapColumn) => (row.kind === 'data' ? column.data : row.kind === 'model' ? column.models[row.model]?.model : residualMap(column.models[row.model]));
  const hovered = cursor ? columns.findIndex((column) => cursor.cell.endsWith(`:${column.key}`)) : -1;
  const readout =
    cursor && hovered >= 0 ? (
      <>
        <span>
          {placeText(frame, cursor.x, cursor.y)} · {columns[hovered].title.toLowerCase()}
        </span>
        {readValues({
          data: cube.data ? at(columns[hovered].data, nx, cursor.x, cursor.y) : undefined,
          error: at(columns[hovered].error, nx, cursor.x, cursor.y),
          models: models.map((m, i) => ({
            model: m,
            value: at(columns[hovered].models[i]?.model, nx, cursor.x, cursor.y),
            residual: shown === 'sigma' ? at(columns[hovered].models[i]?.residual, nx, cursor.x, cursor.y) : undefined,
          })),
          unit: columns[hovered].unit,
        })}
      </>
    ) : null;
  const units = [...new Set(columns.map((column) => column.unit))];
  const residualRows = rows.some((row) => row.kind === 'residual');
  return (
    <>
      <ViewBar switcher={switcher} legend={residualRows && !own ? shown : null}>
        {options}
      </ViewBar>
      <Readout hint={mapHint(models)}>{readout}</Readout>
      <div className="fx-bd-body">
        {error ? (
          <p className="error">{error}</p>
        ) : (
          <>
            <div className="fx-bd-scroll">
              <div className="fx-bd-grid" style={{ gridTemplateColumns: `${LABELS}px ${columnsOf(columns.length, width)}` }}>
                <span />
                {columns.map((column) => (
                  <span key={column.key} className="fx-bd-head-cell">
                    {column.title}
                    {column.unit && <small>{column.unit}</small>}
                  </span>
                ))}
                {rows.map((row) => (
                  <GridRow
                    key={cellKey(row, 'row')}
                    row={row}
                    models={models}
                    data={dataName}
                    mode={shown}
                    // (the rms of differences of maps of several units says nothing)
                    note={
                      row.kind === 'residual' && shown === 'difference' && units.length > 1
                        ? undefined
                        : rowNote(row, models, row.kind === 'residual' ? columns.map((column) => residualMap(column.models[row.model])) : [], shown, units[0] ?? '')
                    }
                  >
                    {columns.map((column, i) => (
                      <Cell
                        key={column.key}
                        id={cellKey(row, column.key)}
                        group="sky"
                        values={mapOf(row, column)}
                        shape={[ny, nx]}
                        range={row.kind === 'residual' ? residualRange(shown, ranges[i]) : ranges[i]}
                        own={ownColours(own, row.kind, colours[i])}
                        diverging={row.kind === 'residual' || column.velocity}
                        width={width}
                        height={height}
                        sky={row === rows[0] && i === 0 ? sky : null}
                        cursor={cursor}
                        linked={linked}
                        onCursor={setCursor}
                        label={`${rowWord(row, models)}, ${column.title.toLowerCase()}`}
                      >
                        {over}
                      </Cell>
                    ))}
                  </GridRow>
                ))}
              </div>
            </div>
            {!own && (
              <Bars>
                {columns.map((column, i) => (
                  <Bar key={column.key} title={column.title} range={ranges[i]} diverging={column.velocity} unit={column.unit} />
                ))}
                {shown === 'sigma' && residualRows && <SigmaBar />}
                {shown === 'difference' && residualRows && (
                  <>
                    {/* (the bars of the differences on a line of their own) */}
                    <span className="fx-bd-bars-break" />
                    {columns.map((column, i) => (
                      <Bar key={`${column.key}-difference`} title={`${column.title}, data − model`} range={residualRange('difference', ranges[i])} diverging unit={column.unit} />
                    ))}
                  </>
                )}
              </Bars>
            )}
            {note && <p className="fx-faint fx-small fx-bd-under">{note}</p>}
            {below}
          </>
        )}
      </div>
    </>
  );
}
