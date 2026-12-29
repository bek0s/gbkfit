// What the fit's own value of a parameter can go back to.
import { withValues } from '@/entities/parameter/setting';
import { isSame } from '@/shared/lib/same';
import { asParam, type SetupParam } from '../groups';

export type WayBack =
  // The property that its galaxy or its lens gives, which shows once the fit's own is out
  | { to: 'piece'; property: unknown }
  // Its default, which has to be a value of the fit's own: the library takes none by itself
  | { to: 'default'; property: unknown };

/**
 * What the fit's own property of a parameter (undefined: it has none) can go back to, given that
 * of its piece (undefined: this gives none). Null: to nothing, as it is there, or as the fit
 * solves it from the data, and would again.
 */
export function wayBackOf(param: SetupParam, own: unknown, ofPiece: unknown): WayBack | null {
  if (own !== undefined && isSame(own, { solve: param.solve })) return null;
  if (ofPiece !== undefined) return own === undefined ? null : { to: 'piece', property: ofPiece };
  if (param.default === null) return null;
  // The limits of a free one stay
  const before = typeof own === 'string' ? undefined : own;
  const property = withValues(before, asParam(param), [param.default]);
  return own !== undefined && isSame(property, own) ? null : { to: 'default', property };
}
