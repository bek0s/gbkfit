// What the views of a galaxy share, given once by their picture.
import { createContext, useContext } from 'react';
import type { ColouredPart } from '@/entities/galaxy/colours';
import type { GalaxyPicture, GalaxyToDraw } from '@/entities/galaxy/queries';
import type { Param } from '@/entities/parameter/param';
import type { GalaxyCurves } from '@/shared/api/contract';
import type { LastAnswer } from '@/shared/lib/useLast';
import type { Scale } from '@/shared/map/scale';
import type { KeptZoom } from '@/shared/map/useZoom';
import type { Orientation } from './content';

export interface ViewsScope {
  // The last that the library could make, while the galaxy has a problem
  galaxy: GalaxyToDraw;
  // As its sheet has them
  params: Param[];
  // Its components and the parts of its mass, with their colours
  components: ColouredPart[];
  mass: ColouredPart[];
  // The component shown alone
  isolated: string | null;
  // What it can be seen by, and what sees it
  observations: string[];
  seenBy: string | null;
  kpcPerArcsec: number | null;
  rings: number[] | null;
  // Whether a component dims the light of the others
  isDusty: boolean;
  // Whether it is all in a plane: seen edge-on, a line
  isFlat: boolean;
  // Whether it is drawn in voxels, which cost far more than pixels
  hasDepth: boolean;
  curves: LastAnswer<GalaxyCurves>;
  // It as seen, small: the whole field of its maps, and which extra outputs its evaluation has
  whole: GalaxyPicture | undefined;
  // The scale of its light
  scale: Scale;
  // The part shown of the maps of an orientation
  zoomOf: (orientation: Orientation) => KeptZoom;
  // The preference that keeps the arrangement of the views
  layoutKey: string;
}

export const ViewsContext = createContext<ViewsScope | null>(null);

export function useGalaxyViews(): ViewsScope {
  const scope = useContext(ViewsContext);
  if (scope === null) throw new Error('a view of a galaxy is used out of its picture');
  return scope;
}
