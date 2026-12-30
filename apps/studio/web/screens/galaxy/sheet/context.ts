// What the parts of the sheet of a galaxy share, given once by the sheet.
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
  // The properties of its parameters
  properties: Properties;
  // The schema of the library, and what it says of the types of components
  defs: Defs;
  types: ComponentTypes;
  // The colours of its components and of the parts of its mass, tokens
  colours: { components: string[]; mass: string[] };
  // The scales of the parts of its mass, at the values of its parameters
  masses: MassScale[];
  // The half-width of the field of the view (arcsec), for the reach of the
  // sliders of lengths and positions
  field: number;
  // The length of an arcsec at the galaxy (kpc), if it is known
  kpcPerArcsec: number | null;
  // Sets an option by its path; moved: where that moves what owns parameters, if
  // it can tell
  set: (path: Path, value: unknown, moved?: OwnerMap) => void;
}

export const GalaxySheetContext = createContext<GalaxySheetScope | null>(null);

export function useGalaxySheet(): GalaxySheetScope {
  const scope = useContext(GalaxySheetContext);
  if (scope === null) throw new Error('a part of the sheet of a galaxy is used out of it');
  return scope;
}
