// The marks of a picture of the sky: the scale bar, the compass and the beam.
import { readable, significant } from '@/shared/lib/format';
import { roundBelow } from '@/shared/lib/numbers';
import { directionOf, lengthText, type Beam, type SkyFrame } from '@/shared/lib/sky';
import { beamText } from '@/shared/lib/widthText';
import { sizeOf, useMapPixels } from './pixels';
import styles from './SkyMarks.module.css';

// Where a map is on the sky, and its beam
export interface Sky {
  frame: SkyFrame;
  // null if the beam is not known
  beam: Beam | null;
}

// The scale bar at the right of a map and the beam at its left. `across` is the number of map
// pixels that the picture is wide. If `kpcPerArcsec` is known, the scale bar gives its length in
// kpc too. A beam that is large compared with the picture is left out.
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

// The marks for the shown part of a map
export function MapSky({ sky, kpcPerArcsec }: { sky: Sky; kpcPerArcsec?: number | null }) {
  const [across] = sizeOf(useMapPixels().shown);
  return <SkyMarks {...sky} across={across} kpcPerArcsec={kpcPerArcsec} />;
}

// The beam, in a square box whose side is the major axis. The box is the same for every angle, so
// the beam never comes too close to the edges of the map.
function BeamMark({
  beam,
  width,
  turn: [dx, dy],
}: {
  beam: Beam;
  width: number;
  turn: [number, number];
}) {
  const { major, minor, name = 'Beam' } = beam;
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
      <title>{`${name}: ${beamText(beam)}`}</title>
      <ellipse className={styles.halo} {...shape} />
      <ellipse {...shape} />
    </svg>
  );
}

// The length of the scale bar (arcsec) for a plane of a half-width: a round length of at most a
// fifth of the plane. The image plane and the source plane of a lens use the same length, so that
// their sizes can be compared.
export function barLength(half: number): number {
  return roundBelow((2 * half) / 5);
}

// A bar of a length in the lower right of a plane of a half-width. The label has the same size in
// every plane.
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

// The directions of north and east, as two arms from a corner. `rota` is the rotation of the map
// (see SkyFrame).
export function Compass({ rota = 0 }: { rota?: number }) {
  const along = (pa: number, length: number) => {
    const angle = ((pa - rota) * Math.PI) / 180;
    return [-Math.sin(angle) * length, -Math.cos(angle) * length];
  };
  const arms = [
    { text: 'N', arm: along(0, 18), at: along(0, 25) },
    { text: 'E', arm: along(90, 18), at: along(90, 25) },
  ];
  // The corner is placed so that both arms and their letters stay within the picture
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
