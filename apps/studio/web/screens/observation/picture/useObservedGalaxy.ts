import { useEvaluation, type Evaluated } from '@/entities/evaluation/queries';
import type { Options } from '@/shared/lib/options';
import { useLast, useLastAnswer } from '@/shared/lib/useLast';
import { TEST, type GalaxyShown } from './useGalaxyShown';

// The kinds of observations that can be drawn: on a grid of pixels, along a slit,
// and in regions
const DRAWN = [
  'pixel_spectra',
  'pixel_moments',
  'pixel_brightness',
  'slit_spectra',
  'region_spectra',
  'region_moments',
];

export const isDrawn = (type: unknown): boolean => DRAWN.includes(String(type));

export interface ObservedGalaxy {
  // What the server drew last, also while it draws the next, or cannot
  data: Evaluated | undefined;
  // The last that was drawn of what was asked
  last: Evaluated | undefined;
  // Whether the next is late
  isLate: boolean;
  // Why it could not be drawn
  failed: string | null;
}

/** What a galaxy observed is called. */
export const nameOf = ({ of }: Evaluated) => ('title' in of ? of.title : undefined);

// The galaxy of the picture as the observation sees it, drawn by the server
export function useObservedGalaxy({
  project,
  options,
  canDraw,
  shown: { galaxy, picked, shift },
  isNoisy,
}: {
  project: string;
  // undefined: not read
  options: Options | undefined;
  // Whether the observation had no error, as last known
  canDraw: boolean;
  shown: GalaxyShown;
  // Whether it is drawn with the noise of the observation too
  isNoisy: boolean;
}): ObservedGalaxy {
  const drawn = useEvaluation(
    galaxy && canDraw && options && isDrawn(options.type)
      ? {
          kind: 'galaxy-through',
          project,
          content: galaxy.options,
          values: galaxy.properties,
          title: galaxy.label,
          observation: options,
          dataset: null,
          // (the test galaxy is moved itself)
          shift: (picked !== null && shift) || [0, 0],
          with_mock: isNoisy,
        }
      : null,
  );
  const { data, error } = useLastAnswer(drawn);
  const last = useLast(drawn.isPlaceholderData ? undefined : drawn.data);
  const label = galaxy?.label;
  const of = label === TEST ? 'the test galaxy' : (label ?? 'the galaxy');
  return {
    data,
    last,
    isLate: drawn.isLate,
    failed: error && `${of}: ${error.message}`,
  };
}
