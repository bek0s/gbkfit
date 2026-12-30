// The scales of one component of the mass of a galaxy, in one line. A halo has its mass, radius,
// circular velocity and concentration at its overdensity, and its scale density and scale radius.
// Any other component has its mass within the largest radius of the galaxy. The values are those at
// the values of the parameters, or those of a fit with their errors. See GalaxyFunctions in the
// library.
import { symbolOf } from '@/entities/galaxy/massScales';
import type { MassScale } from '@/shared/api/contract';
import { significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import styles from './MassScales.module.css';

// A scale that the component has
type KnownScale = MassScale & { value: number };

// Scales without a value are left out.
//
// label: Text before the scales, e.g. the name of the component.
// errorsOf: Return the errors of a scale as text.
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
          {/* The line can break after the dot, not before it. */}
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
