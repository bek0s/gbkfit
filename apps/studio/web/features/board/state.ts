// What a board shows, and what is marked of what it shows. It is kept as the
// board shows other models, e.g. another run of a fit.
import { useState } from 'react';
import type { SkyFrame } from '@/shared/lib/sky';
import type { CutLine } from '@/shared/map/cut';
import { type Pixel } from '@/shared/map/pixels';
import type { useZoom, ZoomView } from '@/shared/map/useZoom';
import type { BoardModel } from './models';
import type { ResidualMode } from './residuals';

// The views of a cube, of maps, of the spectra of a slit and of regions; of
// any of these, the curves of the models; of a run, the posterior of a
// sampler and the progress; and of several runs, their merits and values
export type BoardView =
  | 'cube'
  | 'pv'
  | 'moments'
  | 'maps'
  | 'slit'
  | 'regions'
  | 'curves'
  | 'posterior'
  | 'progress'
  | 'merits'
  | 'values';

// What the views of an observation mark
export interface BoardMarks {
  // The part of its field shown (null: all of it)
  zoom: ZoomView | null;
  // The channel shown (null: that of the most light)
  channel: number | null;
  // The pixel whose spectrum is shown (null: that of the galaxy)
  pixel: Pixel | null;
  // Whether the cuts of a cube are along the axes of its galaxy or drawn,
  // the cut drawn, and that across maps (null: not moved yet)
  cut: 'axes' | 'drawn';
  drawn: CutLine | null;
  across: CutLine | null;
  // The line that the moments are about (null: the first)
  line: string | null;
  // The first of the regions shown
  region: number;
}

const NO_MARKS: BoardMarks = {
  zoom: null,
  channel: null,
  pixel: null,
  cut: 'axes',
  drawn: null,
  across: null,
  line: null,
  region: 0,
};

export interface BoardState {
  // Null: the first
  view: BoardView | null;
  // The text in the place of the view, by its key (null: none)
  text: string | null;
  // Whether the contours of the models are on every picture
  contours: boolean;
  mode: ResidualMode;
  // By the key of each observation
  marks: Record<string, BoardMarks>;
}

export function useBoardState() {
  return useState<BoardState>({
    view: null,
    text: null,
    contours: false,
    mode: 'sigma',
    marks: {},
  });
}

export function marksOf(state: BoardState, key: string): BoardMarks {
  return state.marks[key] ?? NO_MARKS;
}

// The field of the maps of a view
export interface Field {
  frame: SkyFrame | null;
  zoom: ReturnType<typeof useZoom>;
}

// What a view of a board is given
export interface ViewProps {
  // The first gives the data, the same for all
  models: BoardModel[];
  // Whether each is of a run of its own, not a part of one alone
  several: boolean;
  state: BoardState;
  onState: (change: Partial<BoardState>) => void;
  // Of its observation
  marks: BoardMarks;
  onMarks: (change: Partial<BoardMarks>) => void;
  field: Field;
}
