// What the parts of the sheet of a galaxy share. The sheet gives it once.
import { createContext, useContext } from 'react';
import type { MassScale } from '@/shared/api/contract';
import type { ComponentTypes } from '@/entities/galaxy/parts';
import type { Defs } from '@/entities/library/schema';
import type { Param, Properties } from '@/entities/parameter/param';
import type { OwnerMap } from '@/entities/parameter/transition';
import type { Options, Path } from '@/shared/lib/options';
import type { GalaxyDraft } from '../useGalaxyDraft';

export interface GalaxySheetScope {
  project: string;
  draft: GalaxyDraft;
  options: Options;
  params: Param[];
  // The properties of the parameters
  properties: Properties;
  // The definitions of the library's schema, and the traits of the types of components, e.g. their
  // light
  defs: Defs;
  types: ComponentTypes;
  // The colours of the components and of the parts of the mass, as tokens
  colours: { components: string[]; mass: string[] };
  // The scales of the parts of the mass, e.g. a virial radius, at the current values of the
  // parameters
  masses: MassScale[];
  // The half-width of the field in arcsec. The sliders of lengths and positions reach this far.
  field: number;
  // The length of an arcsec at the galaxy, in kpc; null if not known
  kpcPerArcsec: number | null;
  // Sets the option at a path. `moved` says how the change moves the owners of parameters, if the
  // caller knows it.
  set: (path: Path, value: unknown, moved?: OwnerMap) => void;
}

export const GalaxySheetContext = createContext<GalaxySheetScope | null>(null);

export function useGalaxySheet(): GalaxySheetScope {
  const scope = useContext(GalaxySheetContext);
  if (scope === null) throw new Error('a part of the sheet of a galaxy is used out of it');
  return scope;
}
