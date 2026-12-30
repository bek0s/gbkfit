// The maps of a kind, e.g. the velocities: the data, the models and their residuals, side by side.
// The wheel rolls the page and does not zoom the maps. The tools of the bar change the field.
import { coloursOfItem } from '@/entities/dataset/moments';
import { pixelsOf } from '@/entities/evaluation/items';
import { CutEnds } from '@/shared/map/Handles';
import { MapFigure } from '@/shared/map/MapFigure';
import { Crosshair, LineMark, Marks } from '@/shared/map/Marks';
import type { CutLine } from '@/shared/map/cut';
import { type Pixel } from '@/shared/map/pixels';
import { PictureGroup } from '../PictureGroup';
import { useBoardColours } from '../colours';
import { PictureGrid } from '../PictureGrid';
import { layoutIn, type Room } from '../layout';
import { mapRangeOf, type MapKind } from '../mapKinds';
import { pixelPlaceText } from '../models';
import { Readout } from '../Readout';
import { hasResidual, modeOf } from '../residuals';
import { slotsOf } from '../slots';
import type { ViewProps } from '../state';
import { FieldSky } from './FieldSky';

// The pixel under the pointer, and the kind of the map that it is on. The pixel is marked on the
// maps of all kinds.
export type MapHover = { kind: string; at: Pixel } | null;

export function MapGroup({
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
  cut,
  onCut = () => {},
}: Pick<ViewProps, 'models' | 'several' | 'field' | 'state' | 'onState'> & {
  kind: MapKind;
  room: Room;
  // Whether the first map has the marks of the sky
  hasSky?: boolean;
  hover: MapHover;
  onHover: (hover: MapHover) => void;
  // A cut that is drawn over each map. `onCut` changes it when its ends are moved.
  cut?: CutLine;
  onCut?: (cut: CutLine) => void;
}) {
  const { item, maps, unit } = kind;
  const [nx, ny] = pixelsOf(item);
  const title = kind.title.toLowerCase();
  const colours = useBoardColours(`map/${kind.key}`);
  const mode = modeOf(item, state.mode);
  const hasData = item.kinds.includes('data');
  const slots = slotsOf(models, { data: hasData, residual: () => hasData });
  const layout = layoutIn(room, slots, several, true);
  return (
    <PictureGroup title={kind.title}>
      <PictureGrid
        models={models}
        several={several}
        layout={layout}
        compared={maps}
        what={title}
        range={mapRangeOf(kind, models)}
        diverging={coloursOfItem(kind.key) !== 'sequential'}
        unit={unit}
        colours={colours}
        residuals={{
          mode,
          onMode: hasResidual(item, 'sigma') ? (next) => onState({ mode: next }) : null,
        }}
      >
        {(figure, _, { isFirst }) => (
          <MapFigure
            {...figure}
            shape={[ny, nx]}
            size={[layout.side, layout.side]}
            zoom={{ of: field.zoom, wheel: false }}
            onHover={(at) => onHover(at && { kind: kind.key, at })}
          >
            <Marks>
              {cut && <LineMark line={cut} />}
              <Crosshair at={hover?.at ?? null} />
            </Marks>
            {hasSky && isFirst && <FieldSky psf={models[0].evaluated.psf} frame={field.frame} />}
            {cut && <CutEnds line={cut} onChange={onCut} />}
          </MapFigure>
        )}
      </PictureGrid>
      {hover?.kind === kind.key && (
        <Readout
          place={[pixelPlaceText(hover.at, field.frame), title]}
          models={models}
          compared={maps}
          at={({ values }) => values[hover.at[1] * nx + hover.at[0]]}
          mode={mode}
          unit={unit}
        />
      )}
    </PictureGroup>
  );
}
