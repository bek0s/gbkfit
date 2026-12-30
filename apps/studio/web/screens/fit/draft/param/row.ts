// What the parts of the row of a parameter of a new run take.
import type { Defs } from '@/entities/library/schema';
import { freeOption } from '@/entities/parameter/elements';
import type { Param } from '@/entities/parameter/param';
import { limitsOf } from '@/entities/parameter/ranges';
import type { Setting } from '@/entities/parameter/setting';
import type { FreeOptions } from '@/features/options/fitterOptions';
import type { Options, Path } from '@/shared/lib/options';

export interface FitRowProps {
  // solve: how the data give it, if they can, as they do a flux scale
  // step_scale: what a relative step of it is a fraction of
  param: Param & { solve: Options | null; step_scale: number | null };
  setting: Setting;
  property: unknown;
  // The path of its property in the setup, which its problems are at
  path: Path;
  // The half-width of the field (arcsec), for the span of its slider
  field: number;
  // The radii of the rings that its values are of; null: not of rings
  radii: number[] | null;
  // The numbers of a free parameter that the fitter takes
  takes: FreeOptions;
  defs: Defs | undefined;
  // What gives it its properties; null: nothing yet
  from: string | null;
  // Takes out the fit's own, with the words of what it then has; null: it has none
  takeOut: { text: string; onClick: () => void } | null;
  isOpen: boolean;
  onOpen: () => void;
  // Whether the keys of the list act on it
  isCurrent: boolean;
  onFree: (isFree: boolean) => void;
  onSet: (property: unknown) => void;
  // What it can be tied to, by the groups of the list, while it is open
  ties: { title: string; params: Param[] }[];
  // Ties it to an expression; null: to none
  onTie: (expression: string | null) => void;
  // Whether the first expression that it follows is being typed
  isTying: boolean;
  onTying: (isTying: boolean) => void;
  // Has the data give a flux scale, or its own values
  onSolved: (isSolved: boolean) => void;
}

// What each of its values has a box of, in the order of the columns
export const COLUMNS = ['value', 'min', 'max'] as const;
export type ValueColumn = (typeof COLUMNS)[number];
export type End = 'min' | 'max';

export const paramTitle = (param: Param): string => param.title ?? param.name;

export const numberOrNull = (value: unknown): number | null =>
  typeof value === 'number' ? value : null;

// Its limits in the fit, those of its description where the fit gives none
export const limitsInFit = (param: Param, property: unknown): [number | null, number | null] =>
  limitsOf(param, [
    numberOrNull(freeOption(property, 'min')),
    numberOrNull(freeOption(property, 'max')),
  ]);
