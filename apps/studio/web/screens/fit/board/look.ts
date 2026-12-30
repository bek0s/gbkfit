import { useState } from 'react';
import type { CurvesOf } from '@/features/board/fitCurves';
import { useBoardState, type BoardState } from '@/features/board/state';

// What the user looks at in a fit. It is the same for a new run and for each of its runs, so that
// the user can go from one to the other to compare them.
interface Look {
  // The index of the observation that is shown. If a fit has fewer observations, its last one is
  // shown (see observationShown).
  observationIndex: number;
  // The part of the model that is shown beside it, for each observation. Null for none.
  parts: Record<number, string | null>;
  // The galaxy or the component whose curves are shown
  curves: CurvesOf;
}

export interface FitLook extends Look {
  board: BoardState;
  onBoard: (change: (state: BoardState) => BoardState) => void;
  onLook: (change: Partial<Look>) => void;
}

export function useFitLook(): FitLook {
  const [board, onBoard] = useBoardState();
  const [look, setLook] = useState<Look>({
    observationIndex: 0,
    parts: {},
    curves: { galaxyIndex: 0, component: null },
  });
  return { ...look, board, onBoard, onLook: (change) => setLook((l) => ({ ...l, ...change })) };
}

// The index of the observation that is shown in a fit with `count` observations
export const observationShown = (
  { observationIndex }: Pick<Look, 'observationIndex'>,
  count: number,
) => Math.min(observationIndex, Math.max(0, count - 1));

// The index of the galaxy whose curves are shown in a fit with `count` galaxies
export const galaxyShown = ({ curves }: Pick<Look, 'curves'>, count: number) =>
  curves.galaxyIndex < count ? curves.galaxyIndex : 0;
