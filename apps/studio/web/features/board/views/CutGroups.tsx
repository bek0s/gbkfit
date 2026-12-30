// A group of pictures for each cut: its title, and under it the data, the models and their
// residuals, side by side. The offset is across and the velocity up.
//
// The pictures are as tall as they can be with all cuts in the room. The rotation of the models is
// drawn over the first picture of a cut along the major axis. Under the last cut is one colour bar
// for all.
import { useState } from 'react';
import type { PVDiagram } from '@/entities/evaluation/views';
import type { EvaluatedItem } from '@/shared/api/contract';
import { short } from '@/shared/lib/format';
import { edgesOf } from '@/shared/lib/series';
import { unitText } from '@/shared/lib/units';
import { CUT_FOOT, CutAxes } from '@/shared/map/CutAxes';
import { MapFigure } from '@/shared/map/MapFigure';
import { Contour, Crosshair, Marks } from '@/shared/map/Marks';
import { type Pixel } from '@/shared/map/pixels';
import { useBoardColours } from '../colours';
import type { Compared } from '../compared';
import { contoursOf } from '../contours';
import { diagramRange, shapeOf } from '../diagrams';
import { BAR, GAP, layoutIn, OVER, type Room } from '../layout';
import { subjectOf } from '../models';
import { PictureGrid } from '../PictureGrid';
import { HEAD, PictureGroup } from '../PictureGroup';
import { Readout } from '../Readout';
import { hasResidual, type ResidualMode } from '../residuals';
import { slotsOf } from '../slots';
import type { ViewProps } from '../state';
import { RotationDots, RotationKey } from './Rotation';

// The least height of a cut in px
const LEAST = 150;

export interface ShownCut {
  key: string;
  title: string;
  about?: string;
  hint?: string;
  // The size on the sky of a step of a pixel along the cut, in arcsec. Null if it is not known.
  step: number | null;
  // Whether the cut is along the major axis. The rotation of the models is drawn over such a cut.
  isMajor?: boolean;
}

export function CutGroups({
  models,
  several,
  state,
  onState,
  items,
  cuts,
  diagrams,
  mode,
  room,
  isUnderMaps = false,
}: Pick<ViewProps, 'models' | 'several' | 'state' | 'onState'> & {
  // The item of each model that the cuts go through
  items: EvaluatedItem[];
  cuts: ShownCut[];
  // One for each cut
  diagrams: Compared<PVDiagram>[];
  mode: ResidualMode;
  room: Room;
  isUnderMaps?: boolean;
}) {
  const [first] = items;
  const hasData = first.kinds.includes('data');
  const unit = unitText(first.unit);
  const colours = useBoardColours('cuts');
  const [hover, setHover] = useState<{ cut: number; at: Pixel } | null>(null);

  const slots = slotsOf(models, {
    data: hasData,
    residual: (m) => hasResidual(items[m], mode),
  });
  const layout = layoutIn(room, slots, several, true);
  const { side, places } = layout;
  const rows = new Set(places.map(({ row }) => row)).size * cuts.length;
  const left =
    room.height -
    (isUnderMaps ? HEAD + OVER + side + BAR + GAP : 0) -
    cuts.length * HEAD -
    rows * (OVER + CUT_FOOT) -
    (rows - 1) * GAP -
    BAR;
  const height = Math.floor(Math.min(side, Math.max(LEAST, left / rows)));

  const base = hasData ? diagrams[0]?.data : diagrams[0]?.models[0]?.model;
  const range = base ? diagramRange(base) : null;
  // The peak of a model over all of the cuts
  const peakOf = (_: PVDiagram, m: number) =>
    Math.max(0, ...diagrams.map((one) => peakIn(one.models[m]?.model)));
  const subject = subjectOf(models);
  const turning = (subject.part ? [subject] : models).filter(({ evaluated }) => evaluated.rotation);
  return (
    <>
      {cuts.map((cut, c) => {
        const compared = diagrams[c];
        const contours = state.contours ? contoursOf(models, compared, shapeOf, peakOf) : [];
        const rotating = cut.isMajor && cut.step ? turning : [];
        return (
          <PictureGroup
            key={cut.key}
            title={cut.title}
            about={cut.about}
            hint={cut.hint}
            beside={rotating.length > 0 && <RotationKey models={rotating} />}
          >
            <PictureGrid
              models={models}
              several={several}
              layout={layout}
              compared={compared}
              what={cut.title.toLowerCase()}
              range={range}
              unit={unit}
              colours={colours}
              residuals={{
                mode,
                onMode: hasResidual(first, 'sigma') ? (next) => onState({ mode: next }) : null,
              }}
              hasBars={c === cuts.length - 1}
            >
              {(figure, pv, { isFirst, isLeft }) => (
                <MapFigure
                  {...figure}
                  shape={pv ? shapeOf(pv) : [1, 1]}
                  size={[side, height]}
                  onHover={(at) => setHover(at && { cut: c, at })}
                  axes={
                    pv && (
                      <CutAxes
                        size={[side, height]}
                        across={edgesOf(pv.positions, cut.step ?? 1)}
                        up={isLeft ? edgesOf(pv.spectral) : null}
                        unit={cut.step ? '″' : ' px'}
                        upUnit={pv.unit ?? 'channel'}
                      />
                    )
                  }
                >
                  <Marks>
                    {contours.map(({ key, ...contour }) => (
                      <Contour key={key} {...contour} />
                    ))}
                    {isFirst &&
                      pv &&
                      rotating.map(({ key, colour, evaluated }) => (
                        <RotationDots
                          key={key}
                          pv={pv}
                          rotation={evaluated.rotation!}
                          step={cut.step!}
                          colour={colour}
                        />
                      ))}
                    <Crosshair at={hover?.cut === c ? hover.at : null} />
                  </Marks>
                </MapFigure>
              )}
            </PictureGrid>
          </PictureGroup>
        );
      })}
      {hover && (
        <CutReadout
          models={models}
          compared={diagrams[hover.cut]}
          cut={cuts[hover.cut]}
          at={hover.at}
          mode={mode}
          unit={unit}
        />
      )}
    </>
  );
}

const peakIn = (pv: PVDiagram | undefined) => (pv ? diagramRange(pv)[1] : 0);

// The readout of a point of a cut
function CutReadout({
  models,
  compared,
  cut: { title, step },
  at: [x, y],
  mode,
  unit,
}: Pick<ViewProps, 'models'> & {
  compared: Compared<PVDiagram> | undefined;
  cut: ShownCut;
  at: Pixel;
  mode: ResidualMode;
  unit: string;
}) {
  const pv = compared?.data ?? compared?.models[0]?.model;
  if (!compared || !pv) return null;
  const place = [
    title,
    step ? `${short(pv.positions[x] * step)}″` : `${short(pv.positions[x])} px`,
    pv.unit ? `${short(pv.spectral[y])} ${pv.unit}` : `channel ${y}`,
  ];
  return (
    <Readout
      place={place}
      models={models}
      compared={compared}
      at={({ values, positions }) => values[y * positions.length + x]}
      mode={mode}
      unit={unit}
    />
  );
}
