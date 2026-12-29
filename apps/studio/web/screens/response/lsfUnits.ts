// What the units of the widths of an LSF tell of it: the axis it is drawn along,
// and what its widths need to be in km/s.
import type { WidthUnit } from '@/shared/api/contract';
import { KMS } from '@/shared/lib/units';

// The kinds of units, as the library names them: those whose widths span km/s by
// the rest of a line, those of velocities, and those of the channels of the data
const BY_REST = ['wavelength', 'frequency'];
const VELOCITY = 'velocity';
const PIXELS = 'pixels';

export interface LsfUnits {
  // That of the axis it is drawn along by itself; null: its widths share none
  own: string | null;
  // Those of the rest of a line, by their kinds, and that of the widths, which a
  // rest of a number alone is in; null: its widths need no rest
  rest: { kinds: Record<string, string[]>; unit: string } | null;
  // Whether widths of it are of the channels of the data, in pixels or by its
  // Hanning smoothing
  areOfChannels: boolean;
  // Those of its widths but the ones in pixels
  given: string[];
}

// Until the library has described it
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

// The first of its widths, or channels if they are all in pixels, or km/s if it
// has none, e.g. a point
function ownOf(widths: WidthUnit[]): string | null {
  const given = widths.filter(({ kind }) => kind !== PIXELS);
  if (given.length === 0) return widths.length > 0 ? 'pix' : KMS;
  const [{ kind, unit }] = given;
  if (given.some((width) => width.kind !== kind)) return null;
  return kind === VELOCITY ? KMS : unit;
}
