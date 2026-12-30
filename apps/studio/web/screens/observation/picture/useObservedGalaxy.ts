import { useEvaluation, type Evaluated } from '@/entities/evaluation/queries';
import { drawnKindOf } from '@/entities/observation/kinds';
import type { Options } from '@/shared/lib/options';
import { useLast, useLastAnswer } from '@/shared/lib/useLast';
import { TEST, type GalaxyShown } from './useGalaxyShown';

export interface ObservedGalaxy {
  // The last drawing. It stays while the next one is awaited, or if it cannot be drawn.
  data: Evaluated | undefined;
  // The last drawing that is not a placeholder. `data` can be a placeholder from an older request.
  last: Evaluated | undefined;
  // Whether the next drawing is late
  isLate: boolean;
  // Why the galaxy could not be drawn; null if there was no error
  failed: string | null;
}

/** The title of an evaluated galaxy. */
export const evaluatedName = ({ of }: Evaluated) => ('title' in of ? of.title : undefined);

// The galaxy of the picture as the observation sees it
export function useObservedGalaxy({
  project,
  options,
  canDraw,
  shown: { galaxy, picked, shift },
  isNoisy,
}: {
  project: string;
  // undefined until they are read
  options: Options | undefined;
  // Whether the observation had no error in the last description
  canDraw: boolean;
  shown: GalaxyShown;
  // Whether the noise of the observation is added
  isNoisy: boolean;
}): ObservedGalaxy {
  const drawn = useEvaluation(
    galaxy && canDraw && options && drawnKindOf(options.type)
      ? {
          kind: 'galaxy-through',
          project,
          content: galaxy.options,
          values: galaxy.properties,
          title: galaxy.label,
          observation: options,
          dataset: null,
          // The shift of the test galaxy is in its own parameters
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
