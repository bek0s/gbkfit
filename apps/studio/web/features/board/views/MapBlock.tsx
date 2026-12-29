// The maps of a kind, e.g. the velocities: the data, the models and their
// residuals, side by side. The wheel rolls the page: the field is that of the
// tools.
import type { ReactNode } from 'react';
import { MapFigure } from '@/shared/map/MapFigure';
import type { Pixel } from '@/shared/map/cut';
import { Block } from '../Block';
import { useBoardColours } from '../colours';
import { Comparison } from '../Comparison';
import { layoutIn, type Room } from '../layout';
import { rangeOf, type MapKind } from '../mapKinds';
import { placeText, skyIn } from '../models';
import { Readout } from '../Readout';
import { modeOf } from '../residuals';
import { slotsOf } from '../slots';
import type { ViewProps } from '../state';

// The pixel under the pointer, and the kind whose map it is on. It is marked
// on the maps of all of them.
export type MapHover = { kind: string; at: Pixel } | null;

export function MapBlock({
  kind,
  room,
  models,
  several,
  field,
  state,
  onState,
  hasSky = false,
  hover,
  onHover,
  lines,
  children,
}: Pick<ViewProps, 'models' | 'several' | 'field' | 'state' | 'onState'> & {
  kind: MapKind;
  room: Room;
  // Whether the first map has the marks of the sky
  hasSky?: boolean;
  hover: MapHover;
  onHover: (hover: MapHover) => void;
  // What goes over each map, in its pixels and in its box
  lines?: ReactNode;
  children?: ReactNode;
}) {
  const { item, maps, isVelocity, unit } = kind;
  const [nx, ny] = item.model.shape;
  const title = kind.title.toLowerCase();
  const colours = useBoardColours(`map/${kind.key}`);
  const mode = modeOf(item, state.mode);
  const hasData = item.data !== undefined;
  const slots = slotsOf(models, { data: hasData, residual: () => hasData });
  const layout = layoutIn(room, slots, several, true);
  return (
    <Block title={kind.title}>
      <Comparison
        models={models}
        several={several}
        layout={layout}
        compared={maps}
        what={title}
        range={rangeOf(kind, models)}
        diverging={isVelocity}
        unit={unit}
        colours={colours}
        residuals={{ mode, onMode: item.residual ? (next) => onState({ mode: next }) : null }}
      >
        {(figure, _, { isFirst }) => (
          <MapFigure
            {...figure}
            shape={[ny, nx]}
            size={[layout.side, layout.side]}
            zoom={{ of: field.zoom, wheel: false }}
            sky={hasSky && isFirst ? skyIn(models[0].observed, field.frame) : null}
            cursor={hover?.at ?? null}
            onCursor={(at) => onHover(at && { kind: kind.key, at })}
            lines={lines}
          >
            {children}
          </MapFigure>
        )}
      </Comparison>
      {hover?.kind === kind.key && (
        <Readout
          place={[placeText(hover.at, field.frame), title]}
          models={models}
          compared={maps}
          at={({ values }) => values[hover.at[1] * nx + hover.at[0]]}
          mode={mode}
          unit={unit}
        />
      )}
    </Block>
  );
}
