// The marks of a picture of the sky, over any of them: its scale bar, its
// compass and its beam.
import { niceBelow, readable, significant } from '@/shared/lib/format';
import { directionOf, lengthText, type SkyFrame } from '@/shared/lib/sky';
import { sizeOf, useMapPixels } from './pixels';
import styles from './SkyMarks.module.css';

// The beam of the data, the PSF of a radio map
export interface Beam {
  // Its FWHM along its axes (arcsec), and the position angle of the major one
  // (degrees, from north to east)
  major: number;
  minor: number;
  angle: number;
  // What it is called, if not a beam
  name?: string;
}

// The sky that a map is of
export interface Sky {
  frame: SkyFrame;
  // Null: not known
  beam: Beam | null;
}

// The scale bar at the right of a map, as many of its pixels across, with its
// length in kpc too, if it is known, and at its left the beam, if it is known
// and not too large for the part of the map shown
export function SkyMarks({
  frame,
  beam,
  across,
  kpcPerArcsec,
}: Sky & {
  across: number;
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

// The same over a map, of the part of it shown
export function MapSky({ sky, kpcPerArcsec }: { sky: Sky; kpcPerArcsec?: number | null }) {
  const [across] = sizeOf(useMapPixels().shown);
  return <SkyMarks {...sky} across={across} kpcPerArcsec={kpcPerArcsec} />;
}

// In a box as wide as it is long, so that it keeps clear of the edges
// whatever its angle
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
  const shape = {
    cx: 50,
    cy: 50,
    rx: (50 * minor) / major,
    ry: 50,
    transform: `rotate(${(Math.atan2(dx, dy) * 180) / Math.PI} 50 50)`,
  };
  return (
    <svg className={styles.beam} viewBox="0 0 100 100" style={{ width: side, height: side }}>
      <title>{`${name}: ${significant(major, 3)}″ × ${significant(minor, 3)}″ at ${readable(angle, 3)}°`}</title>
      <ellipse className={styles.halo} {...shape} />
      <ellipse {...shape} />
    </svg>
  );
}

// The length of the scale bars (arcsec): a round one, of at most a fifth of the
// image plane, of a half-width; the same in the source plane, so that the
// planes compare
export function barLength(half: number): number {
  return niceBelow((2 * half) / 5);
}

// A bar of a length, in the lower right of a plane of a half-width, its label of
// the same size in every plane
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
    <span className={styles.scale} style={{ width: `${(length / (2 * half)) * 100}%` }}>
      <span>
        {significant(length, 3)}″{kpcPerArcsec !== null && ` ${lengthText(length * kpcPerArcsec)}`}
      </span>
    </span>
  );
}

// North and east, two arms from a corner, as sky charts mark them, on a map
// turned by an angle (see SkyFrame's rota)
export function Compass({ rota = 0 }: { rota?: number }) {
  const along = (pa: number, length: number) => {
    const angle = ((pa - rota) * Math.PI) / 180;
    return [-Math.sin(angle) * length, -Math.cos(angle) * length];
  };
  const arms = [
    { text: 'N', arm: along(0, 18), at: along(0, 25) },
    { text: 'E', arm: along(90, 18), at: along(90, 25) },
  ];
  // The corner off the edges of the box on the sides that the arms go
  const [x, y] = [0, 1].map((i) => 32 - Math.max(0, ...arms.map(({ at }) => at[i])));
  const lines = `M${arms.map(({ arm }) => `${x + arm[0]} ${y + arm[1]}`).join(`L${x} ${y}L`)}`;
  return (
    <svg
      className={styles.compass}
      viewBox="0 0 40 40"
      role="img"
      aria-label={`North ${rota === 0 ? 'up, east left' : `turned by ${readable(rota, 3)}°`}`}
    >
      <path className={styles.halo} d={lines} />
      <path d={lines} />
      {arms.map(({ text, at }) => (
        <text key={text} x={x + at[0]} y={y + at[1] + 4} textAnchor="middle">
          {text}
        </text>
      ))}
    </svg>
  );
}
