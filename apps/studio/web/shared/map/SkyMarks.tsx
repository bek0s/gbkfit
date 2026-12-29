// The marks of a picture of the sky (e.g. of a dataset, a lens, an
// observation): its scale bar, its compass and its beam; and the round
// fields that a zoom steps through.
import { niceBelow, readable, significant } from '@/shared/lib/format';
import { directionOf, type SkyFrame } from '@/shared/lib/sky';

// The beam of the data (the PSF of a radio map): its FWHM along its major
// and its minor axis (arcsec), and the position angle of its major axis
// (degrees, from north to east); and what it is called, if not a beam
export interface Beam {
  major: number;
  minor: number;
  angle: number;
  name?: string;
}

// The sky that a map is of: the frame of its pixels, and the beam of its data
export interface Sky {
  frame: SkyFrame;
  beam: Beam | null;
}

// The marks over a map (its pixels on the sky, and how many it is across):
// a scale bar at its right (its length in kpc too, if it is known), and at
// its left the beam (none, if it is not known, or too large for the part
// of the map shown)
export function SkyMarks({
  frame,
  across,
  beam,
  kpcPerArcsec,
}: {
  frame: SkyFrame;
  across: number;
  beam?: Beam | null;
  kpcPerArcsec?: number | null;
}) {
  const width = across * Math.abs(frame.step[0]);
  return (
    <>
      {beam && beam.major < 0.4 * width && (
        <BeamMark beam={beam} width={width} turn={directionOf(beam.angle, frame)} />
      )}
      <ScaleBar length={barLength(width / 2)} half={width / 2} kpcPerArcsec={kpcPerArcsec} />
    </>
  );
}

// (in a box as wide as it is long, so that it keeps clear of the edges
// whatever its angle)
function BeamMark({
  beam: { major, minor, angle, name = 'Beam' },
  width,
  turn: [dx, dy],
}: {
  beam: Beam;
  width: number;
  turn: [number, number];
}) {
  const side = `${(major / width) * 100}%`;
  return (
    <svg className="sky-beam" viewBox="0 0 100 100" style={{ width: side, height: side }}>
      <title>{`${name}: ${significant(major, 3)}″ × ${significant(minor, 3)}″ at ${readable(angle, 3)}°`}</title>
      <ellipse
        cx={50}
        cy={50}
        rx={(50 * minor) / major}
        ry={50}
        transform={`rotate(${(Math.atan2(dx, dy) * 180) / Math.PI} 50 50)`}
      />
    </svg>
  );
}

// The round fields (their width, arcsec, times a power of ten) a zoom
// steps through: those the server fits the field to (see its lenses)
const ROUND_FIELDS = [1, 1.5, 2, 3, 4, 6, 8];

// The round field next to a field, wider or narrower
export function zoomed(field: number, wider: boolean): number {
  const power = 10 ** Math.floor(Math.log10(field));
  const rounds = [power / 10, power, power * 10].flatMap((p) =>
    ROUND_FIELDS.map((r) => Number((r * p).toPrecision(2))),
  );
  const near = field * 1e-9;
  return wider
    ? rounds.find((r) => r > field + near)!
    : [...rounds].reverse().find((r) => r < field - near)!;
}

// The length of the scale bars (arcsec): a round one (1, 2 or 5 times a
// power of ten) of at most a fifth of the image plane, of a half-width;
// the same in the source plane, so that the planes compare
export function barLength(half: number): number {
  return niceBelow((2 * half) / 5);
}

// A bar of a length, in the lower right of a plane of a half-width (its
// label of the same size in every plane)
export function ScaleBar({
  length,
  half,
  kpcPerArcsec = null,
}: {
  length: number;
  half: number;
  kpcPerArcsec?: number | null;
}) {
  return (
    <span className="sky-scale" style={{ width: `${(length / (2 * half)) * 100}%` }}>
      <span>
        {significant(length, 3)}″{kpcPerArcsec !== null && ` ${lengthText(length * kpcPerArcsec)}`}
      </span>
    </span>
  );
}

// A length in space, in kpc, or, of less than a tenth of one, in pc
export function lengthText(kpc: number, digits = 2): string {
  return kpc < 0.1 ? `${significant(kpc * 1000, digits)} pc` : `${significant(kpc, digits)} kpc`;
}

// North and east, two arms from a corner, as sky charts mark them, on a
// map turned by an angle (see SkyFrame's rota)
export function Compass({ rota = 0 }: { rota?: number }) {
  const along = (pa: number, length: number) => {
    const angle = ((pa - rota) * Math.PI) / 180;
    return [-Math.sin(angle) * length, -Math.cos(angle) * length];
  };
  const arms = [
    { text: 'N', arm: along(0, 18), at: along(0, 25) },
    { text: 'E', arm: along(90, 18), at: along(90, 25) },
  ];
  // (the corner off the edges of the box on the sides that the arms go)
  const [x, y] = [0, 1].map((i) => 32 - Math.max(0, ...arms.map(({ at }) => at[i])));
  return (
    <svg
      className="sky-compass"
      viewBox="0 0 40 40"
      role="img"
      aria-label={`North ${rota === 0 ? 'up, east left' : `turned by ${readable(rota, 3)}°`}`}
    >
      <path d={`M${arms.map(({ arm }) => `${x + arm[0]} ${y + arm[1]}`).join(`L${x} ${y}L`)}`} />
      {arms.map(({ text, at }) => (
        <text key={text} x={x + at[0]} y={y + at[1] + 4} textAnchor="middle">
          {text}
        </text>
      ))}
    </svg>
  );
}
