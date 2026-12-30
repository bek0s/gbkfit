// The pictures of a view of a board, side by side: the data, the models and their residuals. Each
// picture has a title. Under the pictures are the colour bar that the data and the models share,
// and that of the residuals.
import type { CSSProperties, ReactNode } from 'react';
import { ColourBar } from '@/shared/map/ColourBar';
import type { MapFigure } from '@/shared/map/MapFigure';
import { HANG } from '@/shared/plot/frame';
import { Caret } from '@/shared/ui/icons/signs';
import { Menu } from '@/shared/ui/overlay/Menu';
import styles from './PictureGrid.module.css';
import type { BoardColours } from './colours';
import type { Compared } from './compared';
import { GAP, type GridCell, type Layout } from './layout';
import type { BoardModel } from './models';
import { residualRange, type ResidualMode } from './residuals';
import { shownIn, slotAbout, slotLabel, pictureTitle } from './slots';

// How the residuals are shown, and what changes it. `onMode` is null if they can only be shown in
// the unit of the data.
export interface Residuals {
  mode: ResidualMode;
  onMode: ((mode: ResidualMode) => void) | null;
}

// The props that every picture has, whatever it draws
type Figure = Pick<
  Parameters<typeof MapFigure>[0],
  'title' | 'about' | 'values' | 'range' | 'diverging' | 'label' | 'stretch' | 'onStretch'
>;

export function PictureGrid<T extends { values: Float32Array }>({
  models,
  several,
  layout,
  compared,
  what,
  range,
  diverging = false,
  unit,
  colours,
  residuals,
  hasBars = true,
  spectrum,
  children,
}: {
  models: BoardModel[];
  several: boolean;
  layout: Layout;
  compared: Compared<T>;
  // What the pictures show, e.g. a channel. The label of each picture says it.
  what: string;
  // The range of the colours of the data and the models. Null if it is not known yet.
  range: [number, number] | null;
  diverging?: boolean;
  unit: string;
  colours: BoardColours;
  residuals: Residuals;
  // Whether the grid has colour bars. If not, another grid under it has them for both.
  hasBars?: boolean;
  // The spectrum. The layout gives its place.
  spectrum?: ReactNode;
  // Draws a picture of the grid. `one` is what it shows, undefined if it is not read yet.
  children: (
    figure: Figure,
    one: T | undefined,
    place: { isFirst: boolean; isLeft: boolean },
  ) => ReactNode;
}) {
  const { slots, side, columns, places, alone } = layout;
  const rangeOfResiduals = residualRange(residuals.mode, range);
  // The numbers of the axis of a spectrum in the second column are in the gap before it
  const hangs = spectrum !== undefined && !alone && layout.spectrum.column > 1;
  return (
    <div
      className={styles.grid}
      style={{
        gridTemplateColumns: hangs ? `${side}px minmax(0, 1fr)` : `repeat(${columns}, ${side}px)`,
        columnGap: hangs ? HANG + 6 : GAP,
      }}
    >
      {slots.map((slot, i) => {
        const one = shownIn(compared, slot);
        const isResidual = slot.kind === 'residual';
        const figure = {
          title: pictureTitle(slot, models, several),
          about: slotAbout(slot, models, several, residuals.mode, one?.values),
          label: `${slotLabel(slot, models)}, ${what}`,
          values: one?.values,
          range: isResidual ? rangeOfResiduals : range,
          diverging: isResidual || diverging,
          ...(isResidual ? colours.residual : colours.values),
        };
        return (
          <div key={`${slot.kind}${slot.model}`} style={placeStyle(places[i])}>
            {children(figure, one, { isFirst: i === 0, isLeft: places[i].column === 1 })}
          </div>
        );
      })}
      {hasBars && (
        <div className={styles.bar} style={placeStyle(layout.bar)}>
          <ColourBar range={range} diverging={diverging} unit={unit} {...colours.values} />
        </div>
      )}
      {hasBars && layout.residualBar && (
        <div className={styles.bar} style={placeStyle(layout.residualBar)}>
          <ColourBar
            range={rangeOfResiduals}
            diverging
            unit={<ResidualUnit unit={unit} {...residuals} />}
            {...colours.residual}
          />
        </div>
      )}
      {spectrum !== undefined && (
        // A spectrum in a row of its own is as wide as all of the pictures. A spectrum beside
        // pictures is as tall as a picture and its colour bar.
        <div
          style={{
            ...placeStyle(layout.spectrum),
            ...(alone
              ? { gridColumn: `${layout.spectrum.column} / -1` }
              : { gridRow: `${layout.spectrum.row} / span 2` }),
          }}
        >
          {spectrum}
        </div>
      )}
    </div>
  );
}

// A row of pictures has a gap over it, but the first. A row of colour bars has none.
const placeStyle = ({ row, column, span }: GridCell): CSSProperties => ({
  gridRow: String(row),
  gridColumn: `${column} / span ${span}`,
  marginTop: row > 1 && row % 2 === 1 ? GAP : undefined,
});

// The unit of the residuals. It is a menu if they can also be shown in σ.
function ResidualUnit({ unit, mode, onMode }: Residuals & { unit: string }) {
  if (onMode === null) return unit;
  const inData = unit || 'as the data';
  return (
    <Menu
      label="The unit of the residual"
      side="end"
      entries={[
        {
          label: 'σ',
          description: 'Over the noise',
          current: mode === 'sigma',
          onClick: () => onMode('sigma'),
        },
        {
          label: inData,
          description: 'Data less model',
          current: mode === 'difference',
          onClick: () => onMode('difference'),
        },
      ]}
      target={
        <button type="button" className={styles.unit} title="The unit of the residual">
          {mode === 'sigma' ? 'σ' : inData}
          <Caret />
        </button>
      }
    />
  );
}
