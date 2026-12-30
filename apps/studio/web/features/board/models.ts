// What a board compares: the models of an observation with its data, as a
// fit evaluates them (see the server's Evaluation).
import { isCube, isPlane } from '@/entities/evaluation/items';
import type { Evaluated } from '@/entities/evaluation/queries';
import { drawnKindOf } from '@/entities/observation/kinds';
import type { EvaluatedItem } from '@/shared/api/contract';
import { short } from '@/shared/lib/format';
import { pixelOf, skyText, type SkyFrame } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import { type Pixel } from '@/shared/map/pixels';

export interface BoardModel {
  key: string;
  // E.g. 'Best fit', or of several, that of its run
  name: string;
  // What is said of it, e.g. 'at the start values'
  about?: string;
  // As CSS has it
  colour: string;
  // The reduced χ² of its data of the observation
  chi2: number | null;
  evaluated: Evaluated;
  // Whether it is a part of the first model alone, e.g. a component of its
  // galaxy, which has no residuals
  part?: boolean;
}

// What the models are compared in
export type BoardKind = 'cube' | 'regions' | 'slit' | 'maps';

// The kind by the type of the observation, known before it is evaluated; null if no view
// draws the type
export function boardKindOfType(type: string | null | undefined): BoardKind | null {
  const drawnKind = drawnKindOf(type);
  if (!drawnKind) return null;
  const { measures, at } = drawnKind;
  if (measures === 'spectra') return at === 'pixels' ? 'cube' : at;
  return at === 'pixels' ? 'maps' : null;
}

// Null: one that no view draws, e.g. of a moment of each aperture
export function boardKindOf({ evaluated }: BoardModel): BoardKind | null {
  const kind = boardKindOfType(evaluated.observation_type);
  if (kind === 'regions' || kind === 'slit') return kind;
  if (evaluated.items.some(isCube)) return 'cube';
  return evaluated.items.some(isPlane) ? 'maps' : null;
}

// The cube of an observation: its item with channels
export function cubeOf({ evaluated: { items } }: BoardModel): EvaluatedItem {
  return items.find(isCube) ?? items[0];
}

// The item that the maps of an observation are of the size of
export function mapItemOf(model: BoardModel): EvaluatedItem {
  const { items } = model.evaluated;
  return boardKindOf(model) === 'cube' ? cubeOf(model) : (items.find(isPlane) ?? items[0]);
}

// The model that a view is about (its axes, its systemic velocity): the
// part shown alone, if any, else the first
export function subjectOf(models: BoardModel[]): BoardModel {
  return models.find((model) => model.part) ?? models[0];
}

// The pixel at the centre of a model (null: not known)
export function centreOf({ evaluated }: BoardModel, frame: SkyFrame | null): Pixel | null {
  const centre = evaluated.placement?.centre;
  return frame && centre ? pixelOf(centre, frame) : null;
}

// What a channel is called: its velocity, or if that is not known, its number,
// after a word
export function channelTextOf(
  { evaluated }: BoardModel,
  channel: number,
  word = 'Channel',
): string {
  const axis = evaluated.spectral_axis;
  return axis ? `${short(axis.values[channel])} ${unitText(axis.unit)}` : `${word} ${channel}`;
}

export const pixelText = ([x, y]: Pixel): string => `Pixel ${x}, ${y}`;

// Where a pixel is, as a readout says it: its numbers, and on the sky, from the
// pixel that the model measures positions from
export function pixelPlaceText(pixel: Pixel, frame: SkyFrame | null): string {
  return [pixelText(pixel), ...(frame ? [skyText(pixel, frame)] : [])].join(' · ');
}
