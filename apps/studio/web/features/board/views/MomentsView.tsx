// The moments of the cubes of an observation, for the eye only: a block of maps
// of each.
import { useState } from 'react';
import { MOMENTS_SNR } from '@/entities/dataset/moments';
import { LinePick } from '@/features/viewers/LinePick';
import { Failure } from '@/shared/ui/state/Note';
import { BoardBar } from '../BoardBar';
import { BoardBody } from '../BoardBody';
import { useMomentMaps } from '../reads';
import { captionOf } from '../slots';
import type { ViewProps } from '../state';
import { MapBlock, type MapHover } from './MapBlock';

export function MomentsView(props: ViewProps) {
  const { models, several, marks, onMarks, field } = props;
  const { kinds, lines, line, failed } = useMomentMaps(models, marks.line);
  const [hover, setHover] = useState<MapHover>(null);
  const hasData = kinds[0].item.kinds.includes('data');
  return (
    <>
      <BoardBar field={field}>
        <LinePick lines={lines} chosen={line} onChoose={(chosen) => onMarks({ line: chosen })} />
        <span title={hasData ? `Where the data or the model is above ${MOMENTS_SNR}σ` : undefined}>
          {hasData ? 'Computed from the cube, not fitted' : 'Computed from the cube'}
        </span>
      </BoardBar>
      <BoardBody rolls caption={captionOf(models, several)}>
        {(room) =>
          failed ? (
            <Failure>{failed}</Failure>
          ) : (
            kinds.map((kind, i) => (
              <MapBlock
                key={kind.key}
                {...props}
                kind={kind}
                room={room}
                hasSky={i === 0}
                hover={hover}
                onHover={setHover}
              />
            ))
          )
        }
      </BoardBody>
    </>
  );
}
