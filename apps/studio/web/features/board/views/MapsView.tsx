// The maps of moment maps or of an image, which are what is fitted: a block of
// each, and under them the values along a cut across them all.
import { useState } from 'react';
import { CutEnds, CutLine } from '@/shared/map/CutLine';
import { cutThrough } from '@/shared/map/cut';
import { BoardBar } from '../BoardBar';
import { BoardBody } from '../BoardBody';
import { centreOf, subjectOf } from '../models';
import { useItemMaps } from '../reads';
import { captionOf } from '../slots';
import type { ViewProps } from '../state';
import { AlongCut } from './AlongCut';
import { MapBlock, type MapHover } from './MapBlock';

// How far the ends of the cut are from its middle at first, of the map
const REACH = 0.45;

export function MapsView(props: ViewProps) {
  const { models, several, state, marks, onMarks, field } = props;
  const { frame, zoom } = field;
  const kinds = useItemMaps(models, state.mode);
  const [hover, setHover] = useState<MapHover>(null);
  const [nx, ny] = kinds[0].item.model.shape;
  // (at first along the major axis of the model that the maps are about,
  // through its centre)
  const subject = subjectOf(models);
  const cut =
    marks.across ??
    cutThrough(
      [nx, ny],
      frame,
      centreOf(subject, frame),
      subject.observed.placement?.posa ?? null,
      REACH,
    );
  return (
    <>
      <BoardBar field={field} />
      <BoardBody rolls caption={captionOf(models, several)}>
        {(room) => (
          <>
            {kinds.map((kind, i) => (
              <MapBlock
                key={kind.key}
                {...props}
                kind={kind}
                room={room}
                hasSky={i === 0}
                hover={hover}
                onHover={setHover}
                lines={<CutLine line={cut} ny={ny} />}
              >
                <CutEnds
                  shape={[ny, nx]}
                  shown={zoom.shown}
                  line={cut}
                  onChange={(line) => onMarks({ across: line })}
                />
              </MapBlock>
            ))}
            <AlongCut kinds={kinds} models={models} cut={cut} frame={frame} />
          </>
        )}
      </BoardBody>
    </>
  );
}
