// How the pictures of a board share its room.
//
// The pictures of one model are the data, a part of the model, the model and its residuals. They
// are in one row if they are large enough in it, else two to a row.
//
// For several models, the data and the models are in one row and the residuals in a row under it.
// In a narrow room, each model is beside its residuals instead.
//
// The data and the models share a colour bar, and the residuals have one of their own. Both are
// under the pictures. A place is left for a spectrum.
import { FOOT, HANG } from '@/shared/plot/frame';

// The gap between pictures, the height of the name over a picture and the height of the colour bar
// under it, in px
export const GAP = 18;
export const OVER = 24;
export const BAR = 36;

// PLOT: The least height of a plot without its name and its numbers.
//
// LEAST: The least side of a map.
//
// SMALL: If the maps of several models are smaller than this, they are not all shown at once.
//
// ROLLED: The largest side of a map in that case.
//
// All are in px.
const PLOT = 120;
const LEAST = 96;
const SMALL = 130;
const ROLLED = 240;

export interface Room {
  width: number;
  height: number;
}

// What a picture shows: the data, a model or its residuals. `model` is the index of the model,
// which can be a part of another one.
export interface PictureSlot {
  kind: 'data' | 'model' | 'residual';
  model: number;
}

// The place of a picture in the grid. Rows and columns count from 1, and `span` is a number of
// columns. A row of colour bars follows each row of pictures.
export interface GridCell {
  row: number;
  column: number;
  span: number;
}

export interface Arrangement {
  columns: number;
  // One for each slot, in the same order
  places: GridCell[];
  // `bar` is the colour bar of the data and the models, `residualBar` that of the residuals. Null
  // if there are no residuals.
  bar: GridCell;
  residualBar: GridCell | null;
  // The place of a spectrum, and whether the spectrum has a row of its own
  spectrum: GridCell;
  alone: boolean;
}

// An arrangement of pictures with the side of each picture in px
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

// Where each picture goes.
//
// several: Whether the models are of different runs.
//
// wide: For one model, whether all pictures are in one row. For several models, whether the
// residuals are in a row under the models.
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
  // Two pictures to a row. If the last model and the first residuals are in the same row, each of
  // them has its colour bar under it.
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

// The side of the maps of a room, and whether the arrangement is wide (see arranged).
//
// The maps and a spectrum are all seen at once if the maps are not too small for it. If they are,
// each model is beside its residuals and the view rolls.
//
// rolls: Whether the view rolls anyway. The arrangement is then wide if the maps have a side of 150
// px or more in it.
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

// The height of a spectrum. Beside maps, it is that of a map with its name and its colour bar. In a
// row of its own, it is what the maps leave of the room.
export function spectrumHeight({ height }: Room, { side, alone, spectrum }: Layout): number {
  const beside = OVER + side + BAR;
  if (!alone) return beside;
  const rows = (spectrum.row - 1) / 2;
  return Math.max(OVER + PLOT + FOOT, height - rows * (beside + GAP));
}
