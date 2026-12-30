// The scales of a part of the mass of a galaxy, which follow from its parameters (see the library's
// GalaxyFunctions).
import type { MassScale } from '@/shared/api/contract';
import { significant } from '@/shared/lib/format';

// The symbol of a scale: 'M200c' for 'm200c_dark', where dark is the name of the halo, and
// 'M(<600″)' for the mass within a radius
export function symbolOf({ name, component, radius }: MassScale): string {
  if (radius !== null) return `M(<${significant(radius, 3)}″)`;
  const scale = name.slice(0, -component.length - 1);
  return scale === 'rhos'
    ? 'ρs'
    : /^[mv]/.test(scale)
      ? scale[0].toUpperCase() + scale.slice(1)
      : scale;
}
