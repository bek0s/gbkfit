// What follows from the units of the widths of an LSF: the axis that the LSF is drawn along, and
// what is needed to convert the widths to km/s.
import type { WidthUnit } from '@/shared/api/contract';
import { KMS } from '@/shared/lib/units';

// The kinds of units, with their names in the library. Widths of the kinds BY_REST need the rest of
// a line to be converted to km/s. Widths in pixels need the channels of the data.
const BY_REST = ['wavelength', 'frequency'];
const VELOCITY = 'velocity';
const PIXELS = 'pixels';

export interface LsfUnits {
  // The unit of the axis that the LSF is drawn along if no data are chosen; null if the widths are
  // of different kinds
  own: string | null;
  // The units that a rest can have, by kind, and the unit of the widths, which a rest without a
  // unit is in. null if the widths need no rest.
  rest: { kinds: Record<string, string[]>; unit: string } | null;
  // Whether some widths depend on the channels of the data: widths in pixels, or a Hanning
  // smoothing
  areOfChannels: boolean;
  // The units of the widths, without the widths in pixels
  given: string[];
}

// Used until the library has described the LSF
export const NOT_KNOWN: LsfUnits = { own: null, rest: null, areOfChannels: false, given: [] };

export function unitsOf(widths: WidthUnit[], unitsByKind: Record<string, string[]>): LsfUnits {
  const byRest = widths.filter(({ kind }) => BY_REST.includes(kind ?? ''));
  const kinds = BY_REST.filter((kind) => byRest.some((width) => width.kind === kind));
  return {
    own: ownOf(widths),
    rest:
      byRest.length === 0
        ? null
        : {
            kinds: Object.fromEntries(kinds.map((kind) => [kind, unitsByKind[kind]])),
            unit: byRest[0].unit,
          },
    areOfChannels: widths.some(({ kind }) => kind === PIXELS),
    given: widths.filter(({ kind }) => kind !== PIXELS).map(({ unit }) => unit),
  };
}

// The unit of the first width. It is `pix` if all widths are in pixels, and km/s if there are no
// widths, e.g. for a point.
function ownOf(widths: WidthUnit[]): string | null {
  const given = widths.filter(({ kind }) => kind !== PIXELS);
  if (given.length === 0) return widths.length > 0 ? 'pix' : KMS;
  const [{ kind, unit }] = given;
  if (given.some((width) => width.kind !== kind)) return null;
  return kind === VELOCITY ? KMS : unit;
}
