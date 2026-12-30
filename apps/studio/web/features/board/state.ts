// What a board shows and what is marked on it. This state stays while the board changes to other
// models, e.g. to another run of a fit.
import { useState } from 'react';
import type { SkyFrame } from '@/shared/lib/sky';
import type { CutLine } from '@/shared/map/cut';
import { type Pixel } from '@/shared/map/pixels';
import type { useZoom, ZoomView } from '@/shared/map/useZoom';
import type { BoardModel } from './models';
import type { ResidualMode } from './residuals';

// The first six are the views of an observation: of a cube, of maps, of the spectra of a slit and
// of those of regions. The others are the curves of the models, the posterior and the progress of a
// run, and the merits and the values of several runs.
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

// The marks of the views of an observation
export interface BoardMarks {
  // The part of the field that is shown. Null for the whole field.
  zoom: ZoomView | null;
  // The channel that is shown. Null until one is chosen: the view then shows the one at the middle
  // of the light (see firstChannel).
  channel: number | null;
  // The pixel whose spectrum is shown. Null for the spectrum of the galaxy.
  pixel: Pixel | null;
  // `cut` says whether the cuts of a cube are along the axes of its galaxy or drawn by hand.
  // `drawn` is the cut drawn by hand, `across` the cut across maps. Each is null until it is moved.
  cut: 'axes' | 'drawn';
  drawn: CutLine | null;
  across: CutLine | null;
  // The line that the moments are about. Null for the first.
  line: string | null;
  // The first region that is shown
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
  // Null for the first view
  view: BoardView | null;
  // The key of the text that is shown in place of the view. Null for none.
  text: string | null;
  // Whether the contours of the models are drawn over every picture
  contours: boolean;
  mode: ResidualMode;
  // The marks of each observation, by its key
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

// The field that the maps of a view show
export interface Field {
  frame: SkyFrame | null;
  zoom: ReturnType<typeof useZoom>;
}

// The props of a view of a board
export interface ViewProps {
  // The first model has the data, which are the same for all
  models: BoardModel[];
  // Whether the models are of several runs. If not, they are the model of one run and parts of it.
  several: boolean;
  state: BoardState;
  onState: (change: Partial<BoardState>) => void;
  // The marks of the observation that is shown
  marks: BoardMarks;
  onMarks: (change: Partial<BoardMarks>) => void;
  field: Field;
}
