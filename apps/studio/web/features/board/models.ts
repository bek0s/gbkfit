// What a board compares: the data of an observation and models of them, as a fit evaluates them
// (see Evaluation of the server)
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
  // E.g. 'Best fit'. If the models are of several runs, the name of the run.
  name: string;
  // A text beside the name, e.g. 'at the start values'
  about?: string;
  // A colour of CSS
  colour: string;
  // The reduced χ² of the data of the observation
  chi2: number | null;
  evaluated: Evaluated;
  // Whether the model is a part of the first model, e.g. a component of its galaxy. A part has no
  // residuals.
  part?: boolean;
}

// The kinds of observations that a board can draw
export type BoardKind = 'cube' | 'regions' | 'slit' | 'maps';

// The kind of an observation, from its type. The type is known before the observation is evaluated.
// Null if no view draws the type.
export function boardKindOfType(type: string | null | undefined): BoardKind | null {
  const drawnKind = drawnKindOf(type);
  if (!drawnKind) return null;
  const { measures, at } = drawnKind;
  if (measures === 'spectra') return at === 'pixels' ? 'cube' : at;
  return at === 'pixels' ? 'maps' : null;
}

// The kind of an evaluated observation. Null if no view draws it, e.g. a moment of each aperture.
export function boardKindOf({ evaluated }: BoardModel): BoardKind | null {
  const kind = boardKindOfType(evaluated.observation_type);
  if (kind === 'regions' || kind === 'slit') return kind;
  if (evaluated.items.some(isCube)) return 'cube';
  return evaluated.items.some(isPlane) ? 'maps' : null;
}

// The cube of an observation, i.e. its item with channels
export function cubeOf({ evaluated: { items } }: BoardModel): EvaluatedItem {
  return items.find(isCube) ?? items[0];
}

// The item that gives the size of the maps of an observation
export function mapItemOf(model: BoardModel): EvaluatedItem {
  const { items } = model.evaluated;
  return boardKindOf(model) === 'cube' ? cubeOf(model) : (items.find(isPlane) ?? items[0]);
}

// The model that gives a view its axes and its systemic velocity. It is the part that is shown, if
// there is one, else the first model.
export function subjectOf(models: BoardModel[]): BoardModel {
  return models.find((model) => model.part) ?? models[0];
}

// The pixel at the centre of a model. Null if it is not known.
export function centreOf({ evaluated }: BoardModel, frame: SkyFrame | null): Pixel | null {
  const centre = evaluated.placement?.centre;
  return frame && centre ? pixelOf(centre, frame) : null;
}

// The name of a channel: its velocity, or, if that is not known, `word` and its number
export function channelTextOf(
  { evaluated }: BoardModel,
  channel: number,
  word = 'Channel',
): string {
  const axis = evaluated.spectral_axis;
  return axis ? `${short(axis.values[channel])} ${unitText(axis.unit)}` : `${word} ${channel}`;
}

export const pixelText = ([x, y]: Pixel): string => `Pixel ${x}, ${y}`;

// The place of a pixel in a readout: its numbers and its position on the sky. The position is
// measured from the pixel that the model measures its positions from.
export function pixelPlaceText(pixel: Pixel, frame: SkyFrame | null): string {
  return [pixelText(pixel), ...(frame ? [skyText(pixel, frame)] : [])].join(' · ');
}
