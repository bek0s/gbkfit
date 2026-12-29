// The scales of a component of the mass of a galaxy, which its parameters
// give, in a line: of a halo, its mass, radius, circular velocity and
// concentration at its overdensity, and its scale density and radius; of
// any other, its mass within the largest radius of the galaxy (see the
// library's GalaxyFunctions): at the values of its parameters, or of a fit,
// with their errors.
import { symbolOf } from '@/entities/galaxy/massScales';
import type { MassScale } from '@/shared/api/contract';
import { significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import styles from './MassScales.module.css';

// One that its component has
type KnownScale = MassScale & { value: number };

// (label: before them, e.g. the name of the component; errorsOf: the
// errors of a scale as text; those that a component does not have are left
// out)
export function MassScales({
  scales,
  label,
  errorsOf,
}: {
  scales: MassScale[];
  label?: string;
  errorsOf?: (scale: KnownScale) => string;
}) {
  const known = scales.filter((scale): scale is KnownScale => scale.value !== null);
  if (known.length === 0) return null;
  return (
    <p className={styles.scales}>
      {label && `${label}: `}
      {known.map((scale, i) => (
        <span key={scale.name} title={`${scale.name}, as the derived values of a fit call it`}>
          {/* (a line can break after the dot, not before it) */}
          {i > 0 && '\u00a0· '}
          <span>
            {symbolOf(scale)} = {significant(scale.value, 4)}
            {errorsOf?.(scale)} {unitText(scale.unit)}
          </span>
        </span>
      ))}
    </p>
  );
}
