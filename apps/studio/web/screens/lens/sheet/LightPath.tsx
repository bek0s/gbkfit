// The path of the light of a lens: you, the lens at its redshift and the
// source its quoted strengths are of at its own, apart as their distances
// are (comoving, of a flat LCDM of matter density 0.3: a sketch, not the
// cosmology of a setup), with the rays bent at the lens.
import { significant } from '@/shared/lib/format';
import styles from './LightPath.module.css';

const MATTER = 0.3;

function distance(z: number): number {
  let sum = 0;
  const steps = 200;
  for (let i = 0; i < steps; i++) {
    const zz = ((i + 0.5) * z) / steps;
    sum += 1 / Math.sqrt(MATTER * (1 + zz) ** 3 + (1 - MATTER));
  }
  return (sum * z) / steps;
}

// A redshift as written (to 6 digits; ? if none)
function zOf(z: number | undefined): string {
  return z === undefined ? '?' : significant(z, 6);
}

export function LightPath({
  lens,
  source,
}: {
  lens: number | undefined;
  source: number | undefined;
}) {
  const width = 360;
  const x0 = 12;
  const far = distance(Math.max(source ?? 2, (lens ?? 0.5) + 0.2));
  const at = (z: number) => x0 + (distance(z) / far) * (width - 2 * x0);
  const xl = lens === undefined ? width / 3 : at(lens);
  const xs = width - x0;
  // (its name clear of the others)
  const name = Math.max(x0 + 34, Math.min(xs - 48, xl));
  return (
    <svg
      className={styles.path}
      viewBox={`0 0 ${width} 50`}
      role="img"
      aria-label={`The path of the light: you, the lens at z ${zOf(lens)}, the source at z ${zOf(source)}`}
    >
      <title>{`The lens at z ${zOf(lens)}, the source at z ${zOf(source)}`}</title>
      <line className={styles.axis} x1={x0} y1={18} x2={xs} y2={18} />
      <path className={styles.ray} d={`M${x0} 18 Q ${xl} -4 ${xs} 18`} />
      <path className={styles.ray} d={`M${x0} 18 Q ${xl} 40 ${xs} 18`} />
      <circle cx={x0} cy={18} r={4} className={styles.you} />
      <ellipse cx={xl} cy={18} rx={4} ry={10} className={styles.lens} />
      <circle cx={xs} cy={18} r={5} className={styles.source} />
      <text className={styles.label} x={x0 - 8} y={48} textAnchor="start">
        you
      </text>
      <text className={styles.label} x={name} y={48} textAnchor="middle">
        lens
      </text>
      <text className={styles.label} x={xs + 8} y={48} textAnchor="end">
        source
      </text>
    </svg>
  );
}
