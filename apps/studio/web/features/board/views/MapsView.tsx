// The maps of an observation of moment maps or of an image, which are what is fitted. Each kind has
// a group of maps. Under them are the values along a cut across all maps.
import { useState } from 'react';
import { pixelsOf } from '@/entities/evaluation/items';
import { cutThrough } from '@/shared/map/cut';
import { BoardBar } from '../BoardBar';
import { BoardBody } from '../BoardBody';
import { centreOf, subjectOf } from '../models';
import { useItemMaps } from '../reads';
import { captionOf } from '../slots';
import type { ViewProps } from '../state';
import { AlongCut } from './AlongCut';
import { MapGroup, type MapHover } from './MapGroup';

// At first, the ends of the cut are this fraction of the map from its middle
const REACH = 0.45;

export function MapsView(props: ViewProps) {
  const { models, several, state, marks, onMarks, field } = props;
  const { frame } = field;
  const { kinds, failed } = useItemMaps(models, state.mode);
  const [hover, setHover] = useState<MapHover>(null);
  const [nx, ny] = pixelsOf(kinds[0].item);
  // At first, the cut is along the major axis of the model and through its centre
  const subject = subjectOf(models);
  const cut =
    marks.across ??
    cutThrough(
      [nx, ny],
      frame,
      centreOf(subject, frame),
      subject.evaluated.placement?.position_angle ?? null,
      REACH,
    );
  return (
    <>
      <BoardBar field={field} />
      <BoardBody rolls failed={failed} caption={captionOf(models, several)}>
        {(room) => (
          <>
            {kinds.map((kind, i) => (
              <MapGroup
                key={kind.key}
                {...props}
                kind={kind}
                room={room}
                hasSky={i === 0}
                hover={hover}
                onHover={setHover}
                cut={cut}
                onCut={(across) => onMarks({ across })}
              />
            ))}
            <AlongCut kinds={kinds} models={models} cut={cut} frame={frame} />
          </>
        )}
      </BoardBody>
    </>
  );
}
