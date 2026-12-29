// The scales of a component of the mass of a galaxy, which its parameters
// give (see the library's GalaxyFunctions).
import type { components } from '@/shared/api/contract';
import { significant } from '@/shared/lib/format';

export type MassScale = components['schemas']['MassScaleInfo'];

// The symbol of a scale (e.g. 'M200c' of 'm200c_dark', of the halo dark;
// 'M(<600″)' of a mass within a radius)
export function symbolOf({ name, component, within }: MassScale): string {
  if (within !== null) return `M(<${significant(within, 3)}″)`;
  const scale = name.slice(0, -component.length - 1);
  return scale === 'rhos'
    ? 'ρs'
    : /^[mv]/.test(scale)
      ? scale[0].toUpperCase() + scale.slice(1)
      : scale;
}
