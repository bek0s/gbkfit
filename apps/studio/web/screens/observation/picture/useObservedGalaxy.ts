import { useDebouncedValue } from '@mantine/hooks';
import { useEffect, useMemo, useState } from 'react';
import { useEvaluation, type Evaluated } from '@/entities/evaluation/queries';
import type { Options } from '@/entities/library/schema';
import { useLast, useLastAnswer } from '@/shared/lib/useLast';
import { TEST, type DrawnGalaxy, type GalaxyShown, type Offset } from './useGalaxyShown';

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

// What the views are of
interface Asked {
  galaxy: DrawnGalaxy | null;
  options: Options;
  canDraw: boolean | null;
  // How far the server moves a galaxy of the project that is dragged
  moved: Offset | null;
}

export interface ObservedGalaxy {
  asked: Asked;
  // What the server drew last, also while it draws the next, or cannot
  data: Evaluated | undefined;
  // The last that was drawn of what was asked
  last: Evaluated | undefined;
  isFetching: boolean;
  // Why it could not be drawn
  failed: string | null;
}

/** What a galaxy observed is called. */
export const nameOf = ({ of }: Evaluated) => ('title' in of ? of.title : undefined);

const SETTLE_MS = 150;

// The galaxy of the picture as the observation sees it, drawn by the server as the
// edits and the knobs settle
export function useObservedGalaxy({
  project,
  options,
  canDraw,
  shown: { galaxy, picked, shift },
  isNoisy,
}: {
  project: string;
  options: Options;
  // Whether the observation has no error; null: not known yet
  canDraw: boolean | null;
  shown: GalaxyShown;
  // Whether it is drawn with the noise of the observation too
  isNoisy: boolean;
}): ObservedGalaxy {
  // Compared by what it says, as each render makes it anew
  const now: Asked = { galaxy, options, canDraw, moved: picked === null ? null : shift };
  const [askedKey] = useDebouncedValue(JSON.stringify(now), SETTLE_MS);
  const asked = useMemo(() => JSON.parse(askedKey) as Asked, [askedKey]);
  const { label } = asked.galaxy ?? {};
  const drawn = useEvaluation(
    asked.galaxy && asked.canDraw === true && isDrawn(asked.options.type)
      ? {
          kind: 'galaxy-through',
          project,
          content: asked.galaxy.options,
          values: asked.galaxy.properties,
          title: asked.galaxy.label,
          observation: asked.options,
          dataset: null,
          shift: asked.moved ?? [0, 0],
          with_mock: isNoisy,
        }
      : null,
  );
  const { data, error } = useLastAnswer(drawn);
  const last = useLast(drawn.isPlaceholderData ? undefined : drawn.data);
  const of = label === TEST ? 'the test galaxy' : (label ?? 'the galaxy');
  return {
    asked,
    data,
    last,
    isFetching: drawn.isFetching,
    failed: error && `${of}: ${error.message}`,
  };
}

const SLOW_MS = 1000;

// Whether something is under way for so long that it is worth saying, which would
// flash of a moment
export function useIsSlow(isUnderWay: boolean): boolean {
  const [isSlow, setSlow] = useState(false);
  useEffect(() => {
    if (!isUnderWay) {
      setSlow(false);
      return;
    }
    const timer = setTimeout(() => setSlow(true), SLOW_MS);
    return () => clearTimeout(timer);
  }, [isUnderWay]);
  return isUnderWay && isSlow;
}
