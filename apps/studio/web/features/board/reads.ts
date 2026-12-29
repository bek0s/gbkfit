// What the views of a board ask the server for, each as what it compares (see
// Compared). The pictures and the plots take these and ask for nothing.
import { FIRST_MOMENTS, momentOfItem, MOMENTS_SNR, unitOfMoment } from '@/entities/dataset/moments';
import { lineShown } from '@/features/viewers/LinePick';
import {
  useChannelsOf,
  useMaps,
  useMomentsOf,
  useProfilesOf,
  usePVs,
  useSpectra,
  type PVDiagram,
} from '@/shared/api/queries';
import type { Value } from '@/shared/lib/series';
import { unitText } from '@/shared/lib/units';
import type { Pixel } from '@/shared/map/cut';
import type { Compared } from './compared';
import { cropped, spanOf } from './diagrams';
import { partsWhereLit, type Drawn, type MapKind } from './mapKinds';
import { cubeOf, type BoardModel, type ItemArrays, type ObservedArray } from './models';
import { differenceOf, modeOf, residualOf, type ResidualMode } from './residuals';

// What the arrays of a picture are of: its models, on their grid, and how
// their residuals are shown. While these stay, the arrays before stay as the
// next come.
function pictureKey(models: BoardModel[], mode?: ResidualMode): string {
  return JSON.stringify([models.map(({ key, items }) => [key, items[0].model.shape]), mode]);
}

const cubesOf = (models: BoardModel[]) => models.map(({ items }) => cubeOf(items));

// A channel of a cube
export function useCubeChannel(models: BoardModel[], channel: number, mode: ResidualMode) {
  const cubes = cubesOf(models);
  const [{ data, error }] = cubes;
  const planes = useChannelsOf(
    [data, error, ...cubes.flatMap((cube) => [cube.model, residualOf(cube, mode)])].map(
      (array) => array?.path ?? null,
    ),
    0,
    [channel],
    pictureKey(models, mode),
  );
  return pairedUp(planes.map(([plane]) => plane));
}

// Arrays read in the order of the data, their errors, and of each model its
// values and its residuals, as what they compare
function pairedUp<T>([data, error, ...rest]: (T | undefined)[]): Compared<T> {
  return {
    data,
    error,
    models: Array.from({ length: rest.length / 2 }, (_, m) => ({
      model: rest[2 * m],
      residual: rest[2 * m + 1],
    })),
  };
}

export type Spectrum = readonly Value[];

// The spectra of a cube at a pixel, or of the galaxy: over the pixels where
// the data have signal (npixels), or without data, over all of the field
export function useCubeSpectra(
  models: BoardModel[],
  pixel: Pixel | null,
): { spectra: Compared<Spectrum>; npixels?: number; failed?: string } {
  const cubes = cubesOf(models);
  const [{ data, error }] = cubes;
  const paths = cubes.map((cube) => cube.model.path);
  const isOfGalaxy = pixel === null && data !== undefined;
  const ofGalaxy = useProfilesOf(
    isOfGalaxy ? data.path : undefined,
    paths,
    error?.path,
    MOMENTS_SNR,
    pictureKey(models),
  );
  const ofPixels = useSpectra(
    isOfGalaxy ? [] : [data?.path, error?.path, ...paths],
    pixel,
    pictureKey(models),
  );
  const failed = (ofGalaxy.error ?? ofPixels.error)?.message;
  if (isOfGalaxy) {
    const [first] = ofGalaxy.profiles;
    const spectra = {
      data: first?.data,
      error: first?.error ?? undefined,
      models: ofGalaxy.profiles.map((profile) => ({ model: profile?.model })),
    };
    return { spectra, npixels: first?.npixels, failed };
  }
  const [ofData, ofError, ...ofModels] = ofPixels.spectra.map((spectrum) => spectrum?.values);
  const spectra = { data: ofData, error: ofError, models: ofModels.map((model) => ({ model })) };
  return { spectra, failed };
}

// A slit across a cube: a pixel of it, its angle on the pixels, and how far it
// reaches from the pixel (in pixels; null: to the edges of the cube)
export interface Slit {
  pa: number;
  centre: Pixel;
  reach: number | null;
}

// The diagrams along slits across a cube, each of its reach
export function useCuts(
  models: BoardModel[],
  slits: Slit[],
  mode: ResidualMode,
): { diagrams: Compared<PVDiagram>[]; failed?: string } {
  const cubes = cubesOf(models);
  const [{ data, error }] = cubes;
  const arrays = [data, error, ...cubes.flatMap((cube) => [cube.model, residualOf(cube, mode)])];
  const { diagrams, error: failure } = usePVs(
    slits.flatMap(({ pa, centre }) => arrays.map((array) => ({ path: array?.path, pa, centre }))),
    pictureKey(models, mode),
  );
  return {
    diagrams: slits.map(({ reach }, s) => {
      const whole = diagrams.slice(s * arrays.length, (s + 1) * arrays.length);
      // (all of the positions of the first model, which has them always)
      const span = whole[2] && spanOf(whole[2], reach);
      return pairedUp(whole.map((pv) => (pv && span ? cropped(pv, span) : pv)));
    }),
    failed: failure?.message,
  };
}

// The diagram of the spectra of a slit
export function useSlitSpectra(models: BoardModel[], mode: ResidualMode): Compared<PVDiagram> {
  const items = models.map((model) => model.items[0]);
  const [{ data, error, model }] = items;
  const velocities = models[0].observed.velocities ?? null;
  const [positions, channels] = model.shape;
  const arrays = [data, error, ...items.flatMap((item) => [item.model, residualOf(item, mode)])];
  const diagrams = useArrays(arrays, pictureKey(models, mode)).map(
    (values): PVDiagram | undefined =>
      values && {
        values,
        positions: Array.from({ length: positions }, (_, i) => i - model.rpix[0]),
        spectral: velocities ?? Array.from({ length: channels }, (_, c) => c),
        unit: velocities && 'km/s',
        step: model.step[0],
      },
  );
  return pairedUp(diagrams);
}

// The values of arrays of one channel, in their order (undefined: not read
// yet, or of none)
function useArrays(arrays: (ObservedArray | undefined)[], of: string) {
  const given = arrays.filter((array) => array !== undefined);
  const values = useMaps(
    given.map(({ path }) => ({ path, hdu: 0 })),
    of,
  );
  return arrays.map((array) => array && values[given.indexOf(array)]);
}

// The spectra of regions, those of all of them in an array
export function useRegionSpectra(models: BoardModel[]): Compared<Float32Array> {
  const items = models.map((model) => model.items[0]);
  const [{ data, error }] = items;
  const [ofData, ofError, ...ofModels] = useArrays(
    [data, error, ...items.map((item) => item.model)],
    pictureKey(models),
  );
  return { data: ofData, error: ofError, models: ofModels.map((model) => ({ model })) };
}

const drawn = (values: Float32Array | undefined): Drawn | undefined => values && { values };

// The moments of a cube, for the eye only: of the data, of their signal, and
// of each model, where the data or it has signal (see model_moments_of of the
// server), about the line chosen, if there are several
export function useMomentMaps(
  models: BoardModel[],
  chosen: string | null,
): { kinds: MapKind[]; lines: string[]; line: string | null; failed?: string } {
  // (the lines are of the model of the most: one without a line has no moments
  // of it)
  const lined = models.reduce((most, model) =>
    model.observed.lines.length > most.observed.lines.length ? model : most,
  );
  const { lines } = lined.observed;
  const line = lineShown(lines, chosen);
  const cube = cubeOf(lined.items);
  const errorPath = cube.error?.path ?? null;
  const {
    moments: [ofData, ...ofModels],
    error,
  } = useMomentsOf(
    [
      { path: cube.data?.path, snr: MOMENTS_SNR, data: null, error: errorPath },
      ...models.map((model) => ({
        path:
          line === null || model.observed.lines.includes(line)
            ? cubeOf(model.items).model.path
            : undefined,
        snr: cube.data ? MOMENTS_SNR : 0,
        data: cube.data?.path ?? null,
        error: errorPath,
      })),
    ],
    line,
    pictureKey(models),
  );
  // (moments have no errors, so no residuals over the noise)
  const item: ItemArrays = { ...cube, residual: undefined };
  const kinds = FIRST_MOMENTS.map(({ key, title }): MapKind => {
    const data = ofData?.get(key);
    return {
      key,
      title,
      unit: unitOfMoment(key, cube.model.unit || null),
      isVelocity: key === 'velocity',
      item,
      maps: {
        data: drawn(data),
        models: ofModels.map((moments, m) => {
          const model = moments?.get(key);
          const hasResidual = data && model && !models[m].part;
          return {
            model: drawn(model),
            residual: hasResidual ? drawn(differenceOf(data, model)) : undefined,
          };
        }),
      },
    };
  });
  return { kinds: partsWhereLit(models, 'flux', kinds), lines, line, failed: error?.message };
}

// The title of an item that is a map
const titleOf = (item: string) =>
  item === 'brightness' ? 'Light' : (momentOfItem(item)?.title ?? item);

// The maps of an observation of maps. Their residuals are read both ways, so
// that going from one to the other waits for nothing.
export function useItemMaps(models: BoardModel[], mode: ResidualMode): MapKind[] {
  const maps = models[0].items.filter(({ model }) => model.shape[2] === 1);
  const itemsOf = models.map(({ items }) => new Map(items.map((item) => [item.item, item])));
  const arrays = maps.flatMap(({ item, data, error }) => [
    data,
    error,
    ...itemsOf.flatMap((items) => {
      const own = items.get(item);
      return [own?.model, own?.residual, own?.difference];
    }),
  ]);
  const values = useArrays(arrays, pictureKey(models));
  const of = (array: ObservedArray | undefined) => drawn(array && values[arrays.indexOf(array)]);
  const kinds = maps.map((item): MapKind => ({
    key: item.item,
    title: titleOf(item.item),
    unit: unitText(item.model.unit),
    isVelocity: momentOfItem(item.item)?.key === 'velocity',
    item,
    maps: {
      data: of(item.data),
      error: of(item.error),
      models: itemsOf.map((items) => {
        const own = items.get(item.item);
        return { model: of(own?.model), residual: own && of(residualOf(own, modeOf(item, mode))) };
      }),
    },
  }));
  return partsWhereLit(models, 'moment0', kinds);
}
