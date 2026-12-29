// What a board compares: the models of an observation with its data, as a
// fit evaluates them (see the server's /views/setup-observed).
import { psfEllipse } from '@/entities/observation/observationOptions';
import type { SetupObserved } from '@/shared/api/queries';
import { short } from '@/shared/lib/format';
import { frameOf, pixelOf, skyOf, type SkyFrame } from '@/shared/lib/sky';
import type { Pixel } from '@/shared/map/cut';
import type { Sky } from '@/shared/map/SkyMarks';

// An array of an observation observed (see the server's ObservedArrayInfo)
export type ObservedArray = SetupObserved['arrays'][number];

// The arrays of a data item of an observation
export interface ItemArrays {
  item: string;
  model: ObservedArray;
  data?: ObservedArray;
  error?: ObservedArray;
  // The data minus the model, over the noise, and in the unit of the data
  residual?: ObservedArray;
  difference?: ObservedArray;
}

// Those of each data item of an observation observed, in the order of its
// models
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

export interface BoardModel {
  key: string;
  // E.g. 'Best fit', or of several, that of its run
  name: string;
  // What is said of it, e.g. 'at the start values'
  about?: string;
  // (of CSS)
  colour: string;
  // The reduced χ² of its data of the observation
  chi2: number | null;
  observed: SetupObserved;
  items: ItemArrays[];
  // Whether it is a part of the first model alone, e.g. a component of its
  // galaxy, which has no residuals
  part?: boolean;
}

// What the models are compared in
export type Kind = 'cube' | 'regions' | 'slit' | 'maps';

const KINDS: Record<string, Kind> = {
  pixel_spectra: 'cube',
  pixel_moments: 'maps',
  pixel_brightness: 'maps',
  region_spectra: 'regions',
  slit_spectra: 'slit',
};

// By the type of the observation, before it is evaluated (null: not known)
export function kindOfType(type: string | null | undefined): Kind | null {
  return KINDS[type ?? ''] ?? null;
}

export function kindOf({ observed, items }: BoardModel): Kind {
  const kind = kindOfType(observed.type);
  if (kind === 'regions' || kind === 'slit') return kind;
  return items.some((item) => item.model.shape[2] > 1) ? 'cube' : 'maps';
}

// The cube of an observation: its item with channels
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

// The frame of the pixels of an array of an observation on the sky (null:
// not known)
export function frameIn(
  observed: SetupObserved,
  array: ObservedArray | undefined,
): SkyFrame | null {
  return frameOf(array?.step, array?.rpix, observed.rota);
}

// The sky of the maps of an observation, its beam that of its PSF at half
// its maximum
export function skyIn(observed: SetupObserved, frame: SkyFrame | null): Sky | null {
  const psf = psfEllipse(observed.psf);
  return frame && { frame, beam: psf && { ...psf, name: 'PSF' } };
}

// The pixel at the centre of a model (null: not known)
export function centreOf({ observed }: BoardModel, frame: SkyFrame | null): Pixel | null {
  const [x, y] = observed.placement?.centre ?? [];
  return frame && x !== undefined && y !== undefined ? pixelOf([x, y], frame) : null;
}

export const pixelText = ([x, y]: Pixel): string => `Pixel ${x}, ${y}`;

// Where a pixel is on the sky, in arcsec from the pixel that the model
// measures positions from
export function skyText(pixel: Pixel, frame: SkyFrame): string {
  const [dx, dy] = skyOf(pixel, frame).map((v) => `${short(v)}″`);
  return `(${dx}, ${dy})`;
}

// Both, as a readout says where it is
export function placeText(pixel: Pixel, frame: SkyFrame | null): string {
  return [pixelText(pixel), ...(frame ? [skyText(pixel, frame)] : [])].join(' · ');
}
