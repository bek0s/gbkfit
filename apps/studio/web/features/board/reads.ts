// What the views of a board ask the server for, each as what it compares (see
// Compared), and why it could not be read, if it failed. The pictures and the
// plots take these and ask for nothing.
import {
  FIRST_MOMENTS,
  lineShown,
  momentOfItem,
  MOMENTS_SNR,
  unitOfMoment,
} from '@/entities/dataset/moments';
import { isPlane } from '@/entities/evaluation/items';
import { useViews, type Evaluated } from '@/entities/evaluation/queries';
import type { PVDiagram, Seen, View, ViewName } from '@/entities/evaluation/views';
import type { ArrayKind, EvaluatedItem } from '@/shared/api/contract';
import type { Value } from '@/shared/lib/series';
import { unitText } from '@/shared/lib/units';
import { type Pixel } from '@/shared/map/pixels';
import { mapped, type Compared } from './compared';
import { cropped, spanOf } from './diagrams';
import { partsWhereLit, type Drawn, type MapKind } from './mapKinds';
import { cubeOf, type BoardModel } from './models';
import { differenceOf, modeOf, RESIDUAL, type ResidualMode } from './residuals';

// What the arrays of a picture are of: its models, on their grid, and how
// their residuals are shown. While these stay, the arrays before stay as the
// next come.
function pictureKey(models: BoardModel[], mode?: ResidualMode): string {
  return JSON.stringify([
    models.map(({ key, evaluated }) => [key, evaluated.items[0].shape]),
    mode,
  ]);
}

// What is asked of a model: its values, and its residuals, if they are shown;
// of the first also the data and their errors, which are the same for all
const kindsOf = (model: number, mode?: ResidualMode): ArrayKind[] => [
  ...(model === 0 ? (['data', 'error'] as const) : []),
  'model',
  ...(mode ? [RESIDUAL[mode]] : []),
];

// A view of each model, as what they compare
function compared<Name extends ViewName, T>(
  views: (View<Name> | undefined)[],
  into: (seen: Seen[Name]) => T,
  mode?: ResidualMode,
): Compared<T> {
  const of = (model: number, kind: ArrayKind) => {
    const seen = views[model]?.of[kind];
    return seen && into(seen);
  };
  return {
    data: of(0, 'data'),
    error: of(0, 'error'),
    models: views.map((_, m) => ({
      model: of(m, 'model'),
      residual: mode && of(m, RESIDUAL[mode]),
    })),
  };
}

type Plane = Seen['planes'];

// The planes of an item of each model
function usePlanes(
  models: BoardModel[],
  itemOf: (model: BoardModel) => EvaluatedItem,
  channel: number,
  mode?: ResidualMode,
): { planes: Compared<Plane>; failed?: string } {
  const { views, error } = useViews<'planes'>(
    models.map((model, m) => ({
      viewed: model.evaluated,
      view: { view: 'planes', item: itemOf(model).name, kinds: kindsOf(m, mode), channel },
    })),
    pictureKey(models, mode),
  );
  return { planes: compared(views, (plane) => plane, mode), failed: error?.message };
}

const firstItem = ({ evaluated }: BoardModel) => evaluated.items[0];

// A channel of a cube
export const useCubeChannel = (models: BoardModel[], channel: number, mode: ResidualMode) =>
  usePlanes(models, cubeOf, channel, mode);

export type Spectrum = readonly Value[];

// The spectra of a cube at a pixel, or of the galaxy: over the pixels where
// the data have signal (npixels), or without data, over all of the field
export function useCubeSpectra(
  models: BoardModel[],
  pixel: Pixel | null,
): { spectra: Compared<Spectrum>; npixels?: number; failed?: string } {
  const isOfGalaxy = pixel === null && cubeOf(models[0]).kinds.includes('data');
  const region = pixel
    ? ({ kind: 'pixel', x: pixel[0], y: pixel[1] } as const)
    : ({ kind: 'field' } as const);
  const { views, error } = useViews<'profiles' | 'spectra'>(
    models.map((model, m) => {
      const asked = { item: cubeOf(model).name, kinds: kindsOf(m) };
      return {
        viewed: model.evaluated,
        view: isOfGalaxy
          ? { view: 'profiles', ...asked, seed_snr: MOMENTS_SNR, mask_of: maskOf(models[0], model) }
          : { view: 'spectra', ...asked, region },
      };
    }),
    pictureKey(models),
  );
  return {
    spectra: compared(views, ({ values }) => values),
    npixels: isOfGalaxy ? views[0]?.answer.npixels : undefined,
    failed: error?.message,
  };
}

// What the signal is measured in that a view of a model is over: the model with
// the data of the board (null: the model itself)
const maskOf = (ofData: BoardModel, model: BoardModel) =>
  model === ofData ? null : ofData.evaluated.of;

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
  const { views, error } = useViews<'pv'>(
    slits.flatMap(({ pa, centre }) =>
      models.map((model, m) => ({
        viewed: model.evaluated,
        view: {
          view: 'pv',
          item: cubeOf(model).name,
          kinds: kindsOf(m, mode),
          position_angle: pa,
          centre_pixel: centre,
          width: 1,
        },
      })),
    ),
    pictureKey(models, mode),
  );
  return {
    diagrams: slits.map(({ reach }, s) => {
      const own = views.slice(s * models.length, (s + 1) * models.length);
      // All of the positions of the first model, which has them always
      const first = own[0]?.of.model;
      const span = first && spanOf(first, reach);
      return compared(own, (pv) => (span ? cropped(pv, span) : pv), mode);
    }),
    failed: error?.message,
  };
}

// The diagram of the spectra of a slit
export function useSlitSpectra(
  models: BoardModel[],
  mode: ResidualMode,
): { diagram: Compared<PVDiagram>; failed?: string } {
  const { planes, failed } = usePlanes(models, firstItem, 0, mode);
  return { diagram: mapped(planes, (plane) => alongSlit(plane, models[0].evaluated)), failed };
}

const alongSlits = new WeakMap<Plane, PVDiagram>();

// The spectra of a slit as a diagram, kept with them, so that it is measured
// once: its positions are in arcsec already
function alongSlit(
  plane: Plane,
  { items, slit_positions: positions, spectral_axis: axis }: Evaluated,
): PVDiagram {
  const kept = alongSlits.get(plane);
  if (kept) return kept;
  const [nchannels, npositions] = items[0].shape;
  const made = {
    values: plane.values,
    positions: positions ?? Array.from({ length: npositions }, (_, i) => i),
    step: positions && 1,
    spectral: axis?.values ?? Array.from({ length: nchannels }, (_, c) => c),
    unit: axis && unitText(axis.unit),
  };
  alongSlits.set(plane, made);
  return made;
}

// The spectra of regions, those of all of them in an array
export function useRegionSpectra(models: BoardModel[]): {
  spectra: Compared<Float32Array>;
  failed?: string;
} {
  const { planes, failed } = usePlanes(models, firstItem, 0);
  return { spectra: mapped(planes, ({ values }) => values), failed };
}

const drawn = (values: Float32Array | undefined): Drawn | undefined => values && { values };

// The moments of a cube, for the eye only: of the data, of their signal, and
// of each model, where the data or it has signal, about the line chosen, if
// there are several
export function useMomentMaps(
  models: BoardModel[],
  chosen: string | null,
): { kinds: MapKind[]; lines: string[]; line: string | null; failed?: string } {
  // The lines are those of the model with the most: one without a line has no
  // moments of it
  const lined = models.reduce((most, model) =>
    model.evaluated.lines.length > most.evaluated.lines.length ? model : most,
  );
  const { lines } = lined.evaluated;
  const line = lineShown(lines, chosen);
  const cube = cubeOf(lined);
  const hasData = cube.kinds.includes('data');
  const asked = models.filter(({ evaluated }) => line === null || evaluated.lines.includes(line));
  const { views, error } = useViews<'moments'>(
    asked.map((model) => ({
      viewed: model.evaluated,
      view: {
        view: 'moments',
        item: cubeOf(model).name,
        kinds: model === lined && hasData ? ['data', 'model'] : ['model'],
        maps: FIRST_MOMENTS.map(({ key }) => key),
        seed_snr: hasData ? MOMENTS_SNR : 0,
        line,
        mask_of: hasData ? maskOf(lined, model) : null,
      },
    })),
    pictureKey(models),
  );
  const viewOfModel = (model: BoardModel) => views[asked.indexOf(model)]?.of;
  // Moments have no errors, so no residuals over the noise
  const item = { ...cube, kinds: cube.kinds.filter((kind) => kind !== 'wresidual') };
  const kinds = FIRST_MOMENTS.map(({ key, title }): MapKind => {
    const data = viewOfModel(lined)?.data?.get(key);
    return {
      key,
      title,
      unit: unitOfMoment(key, cube.unit || null),
      isVelocity: key === 'moment1',
      item,
      maps: {
        data: drawn(data),
        models: models.map((one) => {
          const model = viewOfModel(one)?.model?.get(key);
          const hasResidual = data && model && !one.part;
          return {
            model: drawn(model),
            residual: hasResidual ? drawn(differenceOf(data, model)) : undefined,
          };
        }),
      },
    };
  });
  return { kinds: partsWhereLit(models, kinds), lines, line, failed: error?.message };
}

// The title of an item that is a map
const titleOf = (item: string) =>
  item === 'brightness' ? 'Light' : (momentOfItem(item)?.title ?? item);

const MAPS: ArrayKind[] = ['data', 'error', 'model', 'residual', 'wresidual'];

// The maps of an observation of maps. Their residuals are read both ways, so
// that going from one to the other waits for nothing.
export function useItemMaps(
  models: BoardModel[],
  mode: ResidualMode,
): { kinds: MapKind[]; failed?: string } {
  const items = models[0].evaluated.items.filter(isPlane);
  const asked = items.flatMap((item) =>
    models
      .filter(({ evaluated }) => evaluated.items.some(({ name }) => name === item.name))
      .map((model) => ({ item, model })),
  );
  const { views, error } = useViews<'planes'>(
    asked.map(({ item, model }) => ({
      viewed: model.evaluated,
      view: { view: 'planes', item: item.name, kinds: MAPS, channel: 0 },
    })),
    pictureKey(models),
  );
  const kinds = items.map((item): MapKind => {
    const planes = models.map(
      (own) => views[asked.findIndex((one) => one.item === item && one.model === own)]?.of,
    );
    return {
      key: item.name,
      title: titleOf(item.name),
      unit: unitText(item.unit),
      isVelocity: item.name === 'moment1',
      item,
      maps: {
        data: planes[0]?.data,
        error: planes[0]?.error,
        models: planes.map((of) => ({
          model: of?.model,
          residual: of?.[RESIDUAL[modeOf(item, mode)]],
        })),
      },
    };
  });
  return { kinds: partsWhereLit(models, kinds), failed: error?.message };
}
