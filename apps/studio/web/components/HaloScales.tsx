// The scales of the halos of the mass of a galaxy, which their parameters
// give (its mass, radius, circular velocity and concentration at its
// overdensity, and its scale density and radius; see the library's
// GalaxyFunctions), in a line: at the values of its parameters, or of a
// fit, with their errors.
import type { components } from '../api/schema';
import { significant } from './format';
import { unitText } from './units';

export type HaloScale = components['schemas']['HaloScaleInfo'];

// One that its halo has
type KnownScale = HaloScale & { value: number };

// The symbol of a scale (e.g. 'M200c' of 'm200c_dark', of the halo dark)
export function symbolOf({ name, halo }: HaloScale): string {
  const scale = name.slice(0, -halo.length - 1);
  return scale === 'rhos' ? 'ρs' : /^[mv]/.test(scale) ? scale[0].toUpperCase() + scale.slice(1) : scale;
}

// (label: before them, e.g. the name of the halo; errorsOf: the errors of
// a scale as text; those that a halo does not have are left out)
export function HaloScales({ scales, label, errorsOf }: { scales: HaloScale[]; label?: string; errorsOf?: (scale: KnownScale) => string }) {
  const known = scales.filter((scale): scale is KnownScale => scale.value !== null);
  if (known.length === 0) return null;
  return (
    <p className="halo-scales">
      {label && `${label}: `}
      {known.map((scale, i) => (
        <span key={scale.name} title={`${scale.name}, as the derived values of a fit call it`}>
          {i > 0 && ' · '}
          <span>
            {symbolOf(scale)} = {significant(scale.value, 4)}
            {errorsOf?.(scale)} {unitText(scale.unit)}
          </span>
        </span>
      ))}
    </p>
  );
}
