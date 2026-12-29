// What a board compares (see Board): the models of an observation with its
// data, as a fit evaluates them (see the server's /views/setup-observed),
// and what of them its views share: their arrays, their residuals and the
// range of their colours, the cuts across them, and how they write numbers.
import type { SetupObserved } from '../../api/queries';
import { contourPath } from '../../components/contour';
import { readable, significant } from '../../components/format';
import { robustRange, type Colours } from '../../components/MapPanel';
import {
  directionOf,
  frameOf,
  pixelOf,
  skyAlong,
  skyOf,
  type SkyFrame,
} from '../../components/sky';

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

// The arrays of each data item of an observation observed, in the order of
// its models
export function itemArrays(observed: SetupObserved): ItemArrays[] {
  const of = (kind: string, item: string) =>
    observed.arrays.find((array) => array.kind === kind && array.item === item);
  return observed.arrays
    .filter((array) => array.kind === 'model')
    .map((model) => ({
      item: model.item,
      model,
      data: of('data', model.item),
      error: of('error', model.item),
      residual: of('wresidual', model.item),
      difference: of('residual', model.item),
    }));
}

// A model on the board: its key, its name (e.g. 'Best fit', or of several,
// that of its run), its colour (CSS), the reduced χ² of its data of the
// observation, its evaluation (the observation observed) and the arrays of
// its items; what is said of it (e.g. 'at the start values'); and whether
// it is a part of the first model alone (e.g. a component of its galaxy),
// which has no residuals
export interface BoardModel {
  key: string;
  name: string;
  about?: string;
  colour: string;
  chi2: number | null;
  observed: SetupObserved;
  items: ItemArrays[];
  part?: boolean;
}

// What the models of a board are compared in: a cube, the spectra of
// regions or of a slit, or maps
export type Kind = 'cube' | 'regions' | 'slit' | 'maps';

export function kindOf({ observed, items }: BoardModel): Kind {
  const kind = kindOfType(observed.type);
  if (kind === 'regions' || kind === 'slit') return kind;
  return items.some((item) => item.model.shape[2] > 1) ? 'cube' : 'maps';
}

// The same of an observation not evaluated yet, by its type (null: not
// known)
const KINDS: Record<string, Kind> = {
  pixel_spectra: 'cube',
  pixel_moments: 'maps',
  pixel_brightness: 'maps',
  region_spectra: 'regions',
  slit_spectra: 'slit',
};

export function kindOfType(type: string | null | undefined): Kind | null {
  return KINDS[type ?? ''] ?? null;
}

// The cube of an observation (its item with channels)
export function cubeOf(items: ItemArrays[]): ItemArrays {
  return items.find((item) => item.model.shape[2] > 1) ?? items[0];
}

// The item that the maps of an observation are of the size of
export function mapOf(model: BoardModel): ItemArrays {
  return kindOf(model) === 'cube'
    ? cubeOf(model.items)
    : (model.items.find((item) => item.model.shape[2] === 1) ?? model.items[0]);
}

// The model that a view is about (its axes, its systemic velocity): the
// part shown alone, if any, else the first
export function subjectOf(models: BoardModel[]): BoardModel {
  return models.find((model) => model.part) ?? models[0];
}

// The frame of the pixels of an array of an observation on the sky (none:
// not known)
export function frameIn(
  observed: SetupObserved,
  array: ObservedArray | undefined,
): SkyFrame | null {
  return frameOf(array?.step, array?.rpix, observed.rota);
}

// ---------------------------------------------------------------------------
// The residuals

// The residuals over the noise: the colours span this many σ about 0
const RESIDUAL_SIGMAS = 5;

// How the residuals are shown: over the noise (in σ), or the data minus the
// model (in the unit of the data)
export type ResidualMode = 'sigma' | 'difference';

// The residuals of an item shown so (none without data)
export function residualOf(item: ItemArrays, mode: ResidualMode): ObservedArray | undefined {
  return mode === 'sigma' ? item.residual : item.difference;
}

// The range of the colours of the residuals shown so: over the noise, one
// for all; of the data minus the model, half the range of the colours of
// the data, about 0
export function residualRange(
  mode: ResidualMode,
  data: [number, number] | null,
): [number, number] | null {
  if (mode === 'sigma') return [-RESIDUAL_SIGMAS, RESIDUAL_SIGMAS];
  if (data === null) return null;
  const half = (data[1] - data[0]) / 2 || 1;
  return [-half, half];
}

// The rms of residuals, as their name says it: over the noise (e.g. 'rms
// 4.9σ'), or in the unit of the data; none until they are read, nor of none
export function rmsText(values: Float32Array | undefined, mode: ResidualMode): string | undefined {
  let sum = 0;
  let count = 0;
  for (const v of values ?? []) {
    if (!Number.isFinite(v)) continue;
    sum += v * v;
    count++;
  }
  return count
    ? `rms ${significant(Math.sqrt(sum / count), 2)}${mode === 'sigma' ? 'σ' : ''}`
    : undefined;
}

// The data minus a model, of maps of one size (none of others), kept with
// them: the same array as long as they are, so that its map is drawn once
const differences = new WeakMap<Float32Array, WeakMap<Float32Array, Float32Array>>();

export function differenceOf(data: Float32Array, model: Float32Array): Float32Array | undefined {
  if (data.length !== model.length) return undefined;
  const kept = differences.get(data) ?? new WeakMap<Float32Array, Float32Array>();
  differences.set(data, kept);
  if (!kept.has(model))
    kept.set(
      model,
      data.map((v, i) => v - model[i]),
    );
  return kept.get(model);
}

// The colours of a map of velocities: about the systemic velocity of a
// model, or, if they are not about it (e.g. at starts far from the data),
// about their median
export function middleOf(values: Float32Array, model: BoardModel): Colours {
  const vsys = model.observed.placement?.velocity ?? null;
  const [low, high] = robustRange(values, 'sequential');
  const width = high - low;
  return vsys !== null && vsys > low - width && vsys < high + width ? vsys : 'median';
}

// ---------------------------------------------------------------------------
// The contours of a model

// The levels of the contours of a model: in σ of the data, or without
// errors, fractions of its brightest
const SIGMA_LEVELS = [3, 6, 12, 24];
const PEAK_LEVELS = [1 / 16, 1 / 8, 1 / 4, 1 / 2];

// (said as what they are drawn at, e.g. in a tooltip)
export function levelsText(errors: boolean): string {
  return errors
    ? `at ${SIGMA_LEVELS.join(', ')}σ of the data`
    : `at ${PEAK_LEVELS.map((level) => `1/${1 / level}`).join(', ')} of its brightest`;
}

// The contours of a map (ny by nx) of a model, a path in its pixels (see
// contourPath): of the model over the errors of the data at SIGMA_LEVELS,
// or without errors at PEAK_LEVELS of its peak; kept with the map
const contours = new WeakMap<Float32Array, { of: Float32Array | number; path: string }>();

export function contoursOf(
  model: Float32Array | undefined,
  error: Float32Array | undefined,
  [ny, nx]: [number, number],
  peak: number,
): string {
  if (!model || model.length !== nx * ny) return '';
  const of = error ?? peak;
  const kept = contours.get(model);
  if (kept?.of === of) return kept.path;
  const rows = Array.from({ length: ny }, (_, j) =>
    Array.from({ length: nx }, (_, i) => {
      const value = model[j * nx + i];
      const sigma = error?.[j * nx + i];
      return error ? (sigma && Number.isFinite(sigma) ? value / sigma : 0) : value;
    }),
  );
  const levels = error ? SIGMA_LEVELS : peak > 0 ? PEAK_LEVELS.map((level) => level * peak) : [];
  const path = levels.map((level) => contourPath(rows, level)).join('');
  contours.set(model, { of, path });
  return path;
}

// ---------------------------------------------------------------------------
// Places and cuts

// A pixel of a map (x, y; y up), and a cut across one: its two ends
export type Pixel = [number, number];
export type Line = [Pixel, Pixel];

// The pixel of a position on the grid of an observation, if known
export function pixelAt(
  frame: SkyFrame | null,
  position: number[] | null | undefined,
): Pixel | null {
  if (!frame || !position || position.length < 2) return null;
  return pixelOf([position[0], position[1]], frame);
}

// Where a pixel of an observation is, as a readout says it: its numbers,
// and on the sky, from the pixel the model measures positions from
// (arcsec), if known
export function placeText(frame: SkyFrame | null, [x, y]: Pixel): string {
  const pixel = `Pixel ${x}, ${y}`;
  if (!frame) return pixel;
  const [dx, dy] = skyOf([x, y], frame).map((v) => `${short(v)}″`);
  return `${pixel} · (${dx}, ${dy})`;
}

// The position angle on the sky of the direction from a pixel to another
// (degrees, from north to east: 0 to 360); without a frame, on the pixels
// (from +y towards -x, as the server cuts a cube along it)
export function angleOf([[x0, y0], [x1, y1]]: Line, frame: SkyFrame | null): number {
  const [sx, sy] = frame?.step ?? [1, 1];
  const angle = (Math.atan2(-(x1 - x0) * sx, (y1 - y0) * sy) * 180) / Math.PI + (frame?.rota ?? 0);
  return ((angle % 360) + 360) % 360;
}

// The cut across a map of a shape (nx, ny) and a frame at a position angle,
// its ends as far on the sky (a half of its length, in the units of
// skyAlong) from a pixel, but on the map
function cutAt(
  [nx, ny]: number[],
  frame: SkyFrame | null,
  centre: Pixel,
  pa: number,
  half: number,
): Line {
  const [dx, dy] = directionOf(pa, frame);
  const pixels = half / skyAlong([dx, dy], frame);
  const end = (side: 1 | -1): Pixel => {
    const reach = Math.min(
      pixels,
      ...(
        [
          [dx, centre[0], nx],
          [dy, centre[1], ny],
        ] as const
      ).map(([d, c, n]) =>
        Math.abs(d) < 1e-9 ? Infinity : ((side * d > 0 ? n - 1 : 0) - c) / (side * d),
      ),
    );
    return [centre[0] + side * reach * dx, centre[1] + side * reach * dy];
  };
  return [end(-1), end(1)];
}

// The cut across a map through a pixel (or the middle of the map, if it is
// off it) at a position angle, its ends a fraction of the map from it, or
// without an angle, across the middle of the map
export function cutThrough(
  [nx, ny]: number[],
  frame: SkyFrame | null,
  pixel: Pixel | null,
  pa: number | null,
  fraction: number,
): Line {
  const middle: Pixel = [(nx - 1) / 2, (ny - 1) / 2];
  const centre =
    pixel && pixel[0] >= 0 && pixel[1] >= 0 && pixel[0] <= nx - 1 && pixel[1] <= ny - 1
      ? pixel
      : middle;
  if (pa === null) {
    const y = Math.round((ny - 1) / 2);
    return [
      [Math.round(nx * (0.5 - fraction)), y],
      [Math.round(nx * (0.5 + fraction) - 1), y],
    ];
  }
  return cutAt(
    [nx, ny],
    frame,
    centre,
    pa,
    Math.min(nx * skyAlong([1, 0], frame), ny * skyAlong([0, 1], frame)) * fraction,
  );
}

// A cut turned about its middle to a position angle, as long on the sky
export function turned(shape: number[], frame: SkyFrame | null, line: Line, pa: number): Line {
  const [[x0, y0], [x1, y1]] = line;
  return cutAt(shape, frame, middleOfLine(line), pa, skyAlong([x1 - x0, y1 - y0], frame) / 2);
}

export function middleOfLine([[x0, y0], [x1, y1]]: Line): Pixel {
  return [(x0 + x1) / 2, (y0 + y1) / 2];
}

// The pixels of a map of a shape (nx, ny) along a cut, the nearest of
// every step of a pixel along it from its first end, each with its
// distance from the middle of the cut (pixels)
export function alongCut(
  [nx, ny]: number[],
  [[x0, y0], [x1, y1]]: Line,
): { t: number; x: number; y: number }[] {
  const length = Math.hypot(x1 - x0, y1 - y0);
  const steps = Math.max(1, Math.round(length));
  return Array.from({ length: steps + 1 }, (_, k) => k / steps)
    .map((f) => ({
      t: (f - 0.5) * length,
      x: Math.round(x0 + f * (x1 - x0)),
      y: Math.round(y0 + f * (y1 - y0)),
    }))
    .filter(({ x, y }) => x >= 0 && y >= 0 && x < nx && y < ny);
}

// The ends of an axis of evenly spaced values, of a step: the edges of
// its first and last
export function edgesOf(values: number[], step = 1): [number, number] {
  const half = values.length > 1 ? (values[1] - values[0]) / 2 : 0.5;
  return [(values[0] - half) * step, (values[values.length - 1] + half) * step];
}

// The index of the velocity nearest a velocity (none without either)
export function nearest(velocities: number[] | null, velocity: number | null): number | null {
  if (!velocities || velocities.length === 0 || velocity === null) return null;
  let best = 0;
  velocities.forEach(
    (v, i) => Math.abs(v - velocity) < Math.abs(velocities[best] - velocity) && (best = i),
  );
  return best;
}

// A number of a readout, short: 3 significant digits, or whole from 1000
export function short(value: number): string {
  const size = Math.abs(value);
  return size >= 1000 && size < 1e6 ? value.toFixed(0) : readable(value, 3);
}

// What the arrays of a picture are of: its models, on their grid, and how
// their residuals are shown (while these stay, the arrays before stay as
// the next come)
export function picturedOf(models: BoardModel[], mode?: ResidualMode): string {
  return JSON.stringify([models.map(({ key, items }) => [key, items[0].model.shape]), mode]);
}
