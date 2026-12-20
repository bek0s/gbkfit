// The marks of a picture of the sky (e.g. of a lens, of an observation):
// its scale bar and its compass, and the round fields that a zoom steps
// through.
import { niceBelow, significant } from './format';

// The round fields (their width, arcsec, times a power of ten) a zoom
// steps through: those the server fits the field to (see its lenses)
const ROUND_FIELDS = [1, 1.5, 2, 3, 4, 6, 8];

// The round field next to a field, wider or narrower
export function zoomed(field: number, wider: boolean): number {
  const power = 10 ** Math.floor(Math.log10(field));
  const rounds = [power / 10, power, power * 10].flatMap((p) => ROUND_FIELDS.map((r) => Number((r * p).toPrecision(2))));
  const near = field * 1e-9;
  return wider ? rounds.find((r) => r > field + near)! : [...rounds].reverse().find((r) => r < field - near)!;
}

// The length of the scale bars (arcsec): a round one (1, 2 or 5 times a
// power of ten) of at most a fifth of the image plane, of a half-width;
// the same in the source plane, so that the planes compare
export function barLength(half: number): number {
  return niceBelow((2 * half) / 5);
}

// A bar of a length, in the lower left of a plane of a half-width (its
// label of the same size in every plane)
export function ScaleBar({ length, half }: { length: number; half: number }) {
  return (
    <span className="lp-scale" style={{ width: `${(length / (2 * half)) * 100}%` }}>
      {significant(length, 3)}″
    </span>
  );
}

// North up, east left: two arms from a corner, as sky charts mark them
export function Compass() {
  return (
    <svg className="lp-compass" viewBox="0 0 40 40" aria-label="North up, east left">
      <path d="M32 32V14M32 32H14" />
      <text x={32} y={10} textAnchor="middle">N</text>
      <text x={7} y={32} textAnchor="middle" dominantBaseline="central">E</text>
    </svg>
  );
}
