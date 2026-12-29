import { useState } from 'react';
import type { CurvesOf } from '@/features/board/fitCurves';
import { useBoardState, type BoardState } from '@/features/board/state';

// What is looked at of a fit, the same of a new run and of each of its runs, so that they are
// compared by going from one to the other
interface Look {
  // By its index; it stays the last of a fit that has fewer (see observationShown)
  observation: number;
  // The part of the model shown alone of each observation; null: none
  parts: Record<number, string | null>;
  // What the curves are of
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
    observation: 0,
    parts: {},
    curves: { galaxy: 0, component: null },
  });
  return { ...look, board, onBoard, onLook: (change) => setLook((l) => ({ ...l, ...change })) };
}

// The index of the observation shown, of so many
export const observationShown = ({ observation }: Pick<Look, 'observation'>, count: number) =>
  Math.min(observation, Math.max(0, count - 1));

// The index of the galaxy whose curves are shown, of so many
export const galaxyShown = ({ curves }: Pick<Look, 'curves'>, count: number) =>
  curves.galaxy < count ? curves.galaxy : 0;
