// What the views of a galaxy share. The picture gives it once.
import { createContext, useContext } from 'react';
import type { ColouredPart } from '@/entities/galaxy/colours';
import { galaxyMapOf, type GalaxyPicture, type GalaxyToDraw } from '@/entities/galaxy/queries';
import type { Param } from '@/entities/parameter/param';
import type { GalaxyCurves } from '@/shared/api/contract';
import type { LastAnswer } from '@/shared/lib/useLast';
import type { Scale } from '@/shared/map/scale';
import type { KeptZoom } from '@/shared/map/useZoom';
import type { Orientation } from './content';

export interface ViewsScope {
  // The galaxy to draw. If the current one has a problem, this is the last one that the library
  // could make.
  galaxy: GalaxyToDraw;
  // The parameters of the sheet, for the titles in errors
  params: Param[];
  // The components and the parts of the mass, with their colours
  components: ColouredPart[];
  mass: ColouredPart[];
  // The name of the component shown alone; null for all of them
  isolated: string | null;
  // The observations of the project, and the one that the galaxy is seen by; null if none is chosen
  observations: string[];
  seenBy: string | null;
  kpcPerArcsec: number | null;
  rings: number[] | null;
  // Whether a component is dust, which dims the light of the others
  isDusty: boolean;
  // Whether no component has a height. Edge-on, such a galaxy would be a line.
  isFlat: boolean;
  // Whether a component is rendered in voxels, which cost far more than pixels
  hasDepth: boolean;
  curves: LastAnswer<GalaxyCurves>;
  // A small map of the whole galaxy on the sky. It gives the full field and the list of extra
  // outputs.
  whole: GalaxyPicture | undefined;
  // The scale of the light
  scale: Scale;
  // The zoom of the maps of an orientation
  zoomOf: (orientation: Orientation) => KeptZoom;
  // The name of the preference that stores the arrangement
  layoutKey: string;
}

// Whether the views of the light have something to draw. A component that is shown alone can have no
// light, e.g. dust.
export const hasLight = ({ whole, isolated }: ViewsScope): boolean =>
  !whole || isolated === null || galaxyMapOf(whole, 'surface_brightness', isolated) !== undefined;

export const ViewsContext = createContext<ViewsScope | null>(null);

export function useGalaxyViews(): ViewsScope {
  const scope = useContext(ViewsContext);
  if (scope === null) throw new Error('a view of a galaxy is used out of its picture');
  return scope;
}
