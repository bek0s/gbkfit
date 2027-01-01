// The value to which a parameter returns when the fit's own value is removed.
import { withValues } from '@/entities/parameter/setting';
import { isObject } from '@/shared/lib/options';
import { isSame } from '@/shared/lib/same';
import { asParam, type SetupParam } from '../groups';

export type WayBack =
  // The property from the galaxy or the lens. It counts again when the fit's own property is
  // removed.
  | { to: 'piece'; property: unknown }
  // The default. It must be written into the fit's own layer, because the library does not use a
  // default by itself.
  | { to: 'default'; property: unknown };

/**
 * Where a parameter can return to. `own` is its property in the fit's own layer, and `ofPiece` the
 * property from its piece; both are undefined if there is none. The result is null if there is
 * nothing to return to: the parameter already has this value, or it is solved from the data and
 * would be solved again.
 */
export function wayBackOf(param: SetupParam, own: unknown, ofPiece: unknown): WayBack | null {
  if (param.is_solved_by_default && isSame(own, { solve: param.solve })) return null;
  if (ofPiece !== undefined) return own === undefined ? null : { to: 'piece', property: ofPiece };
  if (param.default === null) return null;
  // A free parameter stays free, with its limits
  const isOther = typeof own === 'string' || (isObject(own) && 'solve' in own);
  const before = isOther ? undefined : own;
  const property = withValues(before, asParam(param), [param.default]);
  return own !== undefined && isSame(property, own) ? null : { to: 'default', property };
}
