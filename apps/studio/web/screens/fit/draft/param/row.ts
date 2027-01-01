// What the parts of the row of a parameter of a new run get
import type { Defs } from '@/entities/library/schema';
import { freeOption } from '@/entities/parameter/elements';
import type { Param } from '@/entities/parameter/param';
import { limitsOf } from '@/entities/parameter/ranges';
import type { Setting } from '@/entities/parameter/setting';
import type { FreeOptions } from '@/features/options/fitterOptions';
import type { Options, Path } from '@/shared/lib/options';

export interface FitRowProps {
  // `solve` says how the data can give the parameter, e.g. a brightness or a flux scale. Null if
  // they cannot. A relative step of the parameter is a fraction of `step_scale`.
  param: Param & { solve: Options | null; step_scale: number | null };
  setting: Setting;
  property: unknown;
  // The path of the property in the setup. The problems of the parameter are at this path.
  path: Path;
  // Half the width of the field in arcsec, for the span of the slider
  field: number;
  // The radii of the rings that the values belong to. Null if they are not of rings.
  radii: number[] | null;
  // The numbers of a free parameter that the fitter uses
  takes: FreeOptions;
  defs: Defs | undefined;
  // What gives the parameter its properties. Null if nothing does yet.
  from: string | null;
  // Takes the property of the fit out again. `text` says what the parameter then has. Null if the
  // fit has no property for it.
  takeOut: { text: string; onClick: () => void } | null;
  isOpen: boolean;
  onOpen: () => void;
  // Whether the keys of the list act on this row
  isCurrent: boolean;
  onFree: (isFree: boolean) => void;
  onSet: (property: unknown) => void;
  // The parameters that this one can be tied to, in the groups of the list. They are given only
  // while the row is open.
  ties: { title: string; params: Param[] }[];
  // Ties the parameter to an expression, or to nothing if it is null
  onTie: (expression: string | null) => void;
  // Whether the user is typing the first expression of the parameter
  isTying: boolean;
  onTying: (isTying: boolean) => void;
  // Has the parameter solved from the data, or gives it a value of its own
  onSolved: (isSolved: boolean) => void;
}

// The boxes of a value, in the order of the columns
export const COLUMNS = ['value', 'min', 'max'] as const;
export type ValueColumn = (typeof COLUMNS)[number];
export type End = 'min' | 'max';

export const paramTitle = (param: Param): string => param.title ?? param.name;

export const numberOrNull = (value: unknown): number | null =>
  typeof value === 'number' ? value : null;

// The limits of a parameter in the fit. A limit that the fit does not give is that of the
// description of the parameter.
export const limitsInFit = (param: Param, property: unknown): [number | null, number | null] =>
  limitsOf(param, [
    numberOrNull(freeOption(property, 'min')),
    numberOrNull(freeOption(property, 'max')),
  ]);
