// How the pictures of a board share its room. Those of one model: the data,
// a part of the model, the model and its residuals, in one row if they are
// large enough so, else two to a row; of several models, the data and each
// model in a row, and their residuals under them, or, in a narrow room, each
// model beside its residuals. Under them, the colour bar that the data and
// the models share, and that of the residuals; and a place left for a
// spectrum.
import { FOOT, HANG } from '@/shared/plot/frame';

// The gap between pictures, and the height of a name over one and of a
// colour bar under one (px)
export const GAP = 18;
export const OVER = 24;
export const BAR = 36;

// The least height of a plot, less its name and its numbers; and the least
// side of a map, under which the maps of several models do not all have to
// be seen at once, and that which they then have at most (px)
const PLOT = 120;
const LEAST = 96;
const SMALL = 130;
const ROLLED = 240;

export interface Room {
  width: number;
  height: number;
}

// A picture: of the data, of a model (by its index: also of a part alone),
// or of its residuals
export interface PictureSlot {
  kind: 'data' | 'model' | 'residual';
  model: number;
}

// The place of a picture in the grid (its row and its column, from 1, and
// how many columns it spans); each row of pictures has a row of colour bars
// after it
export interface GridCell {
  row: number;
  column: number;
  span: number;
}

export interface Arrangement {
  columns: number;
  // Of each slot, in their order
  places: GridCell[];
  // Of the colour bar of the data and the models, and of that of the
  // residuals (null: without any)
  bar: GridCell;
  residualBar: GridCell | null;
  // Where a spectrum goes, and whether it is in a row of its own
  spectrum: GridCell;
  alone: boolean;
}

// How pictures are laid out in their room, with the side of each (px)
export interface Layout extends Arrangement {
  slots: PictureSlot[];
  side: number;
}

export function layoutIn(
  room: Room,
  slots: PictureSlot[],
  several: boolean,
  rolls = false,
): Layout {
  const { side, wide } = sideOf(room, slots, several, rolls);
  return { slots, side, ...arranged(slots, several, wide) };
}

// Where the pictures go (several: of several models, each of its own run);
// wide: a row for all of one model
export function arranged(slots: PictureSlot[], several: boolean, wide: boolean): Arrangement {
  const residuals = slots.filter(({ kind }) => kind === 'residual').length;
  const others = slots.length - residuals;
  if (several) {
    const columns = wide ? others : 2;
    const places = slots.map(({ kind, model }): GridCell => {
      if (kind === 'data') return { row: 1, column: 1, span: 1 };
      const column = wide ? model + 2 : kind === 'model' ? 1 : 2;
      return { row: wide ? (kind === 'model' ? 1 : 3) : 2 * model + 3, column, span: 1 };
    });
    const last = wide ? 4 : 2 * (others - 1) + 2;
    return {
      columns,
      places,
      bar: wide ? { row: 2, column: 1, span: columns } : { row: last, column: 1, span: 1 },
      residualBar: residuals ? { row: last, column: 2, span: wide ? residuals : 1 } : null,
      spectrum: wide ? { row: 3, column: 1, span: 1 } : { row: 1, column: 2, span: 1 },
      alone: false,
    };
  }
  if (wide) {
    return {
      columns: slots.length,
      places: slots.map((_, i) => ({ row: 1, column: i + 1, span: 1 })),
      bar: { row: 2, column: 1, span: others },
      residualBar: residuals ? { row: 2, column: others + 1, span: residuals } : null,
      spectrum: { row: 3, column: 1, span: slots.length },
      alone: true,
    };
  }
  // Two to a row: the bar of the data and the models under the last of
  // these, beside that of the residuals if they share its row
  const place = (i: number): GridCell => ({
    row: 2 * Math.floor(i / 2) + 1,
    column: (i % 2) + 1,
    span: 1,
  });
  const under = ({ row, column }: GridCell, span: number): GridCell => ({
    row: row + 1,
    column,
    span,
  });
  const shared = residuals > 0 && others % 2 === 1;
  const alone = slots.length % 2 === 0;
  return {
    columns: 2,
    places: slots.map((_, i) => place(i)),
    bar:
      shared || others === 1
        ? under(place(others - 1), 1)
        : { row: place(others - 1).row + 1, column: 1, span: 2 },
    residualBar: residuals ? under(place(others), 1) : null,
    spectrum: alone ? { row: slots.length + 1, column: 1, span: 2 } : place(slots.length),
    alone,
  };
}

// The side of the maps of a room, and whether they are in a row each kind
// (see arranged). All of them are seen at once, with a spectrum, if they
// can be, and are not too small so (else each model beside its residuals,
// and the view rolls); or, of a view that rolls, each row of them is, no
// smaller than they are in the other views.
export function sideOf(
  { width, height }: Room,
  slots: PictureSlot[],
  several: boolean,
  rolls = false,
): { side: number; wide: boolean } {
  const residuals = slots.filter(({ kind }) => kind === 'residual').length;
  const others = slots.length - residuals;
  const columns = several ? others : slots.length;
  const inRow = (width - (columns - 1) * GAP) / columns;
  const row = OVER + BAR;
  const wide = several
    ? Math.min(inRow, (height - 2 * row - GAP) / 2)
    : Math.min(inRow, height - row - GAP - OVER - FOOT - PLOT);
  if (rolls) {
    const isWide = wide >= 150;
    return { side: Math.floor(Math.max(LEAST, isWide ? wide : (width - GAP) / 2)), wide: isWide };
  }
  const rows = several ? others : Math.ceil((slots.length + 1) / 2);
  const narrow = Math.min((width - HANG - 6) / 2, (height - rows * row - (rows - 1) * GAP) / rows);
  const isWide = wide >= 0.87 * narrow;
  if (several && Math.max(wide, narrow) < SMALL)
    return {
      side: Math.floor(Math.max(LEAST, Math.min(ROLLED, (width - HANG - 6) / 2))),
      wide: false,
    };
  return { side: Math.floor(Math.max(LEAST, isWide ? wide : narrow)), wide: isWide };
}

// The height of a spectrum beside maps of a side: as tall as one with its
// bar, or, in a row of its own, what is left of the room
export function spectrumHeight({ height }: Room, { side, alone, spectrum }: Layout): number {
  const beside = OVER + side + BAR;
  if (!alone) return beside;
  const rows = (spectrum.row - 1) / 2;
  return Math.max(OVER + PLOT + FOOT, height - rows * (beside + GAP));
}
