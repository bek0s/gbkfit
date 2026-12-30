// The values of a map along a cut: at every pixel that is nearest to the cut, from its first end to
// its second. The data are dots with their errors, and each model is a line in its colour. The map
// can be chosen. At first it is the map of the velocities, if there is one.
import { useState } from 'react';
import { pixelsOf } from '@/entities/evaluation/items';
import { short } from '@/shared/lib/format';
import { directionOf, skyAlong } from '@/shared/lib/sky';
import { alongCut, angleOf, type CutLine } from '@/shared/map/cut';
import { ProfilePlot } from '@/shared/plot/ProfilePlot';
import { Segments } from '@/shared/ui/field/Segments';
import { Figure, FigureBody } from '@/shared/ui/view/Figure';
import { mapped } from '../compared';
import { modelLines } from '../lines';
import type { MapKind } from '../mapKinds';
import { pixelPlaceText, type BoardModel } from '../models';
import { PictureGroup } from '../PictureGroup';
import { Readout } from '../Readout';
import type { Field } from '../state';

// The height of the plot with its title in px
const HEIGHT = 268;

export function AlongCut({
  kinds,
  models,
  cut,
  frame,
}: {
  kinds: MapKind[];
  models: BoardModel[];
  cut: CutLine;
  frame: Field['frame'];
}) {
  const [chosen, setChosen] = useState<string | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const kind =
    kinds.find(({ key }) => key === chosen) ??
    kinds.find(({ key }) => key === 'moment1') ??
    kinds[0];
  const [nx, ny] = pixelsOf(kind.item);
  const points = alongCut([nx, ny], cut);
  const step = skyAlong(directionOf(angleOf(cut, null), null), frame);
  const along = mapped(kind.maps, ({ values }) => points.map(({ x, y }) => values[y * nx + x]));
  const at = hover === null ? undefined : points[hover];
  return (
    <PictureGroup
      title="Along the cut"
      beside={
        kinds.length > 1 && (
          <div data-export="skip">
            <Segments
              label="The map along the cut"
              value={kind.key}
              onChange={setChosen}
              options={kinds.map(({ key, title }) => ({ value: key, label: title }))}
            />
          </div>
        )
      }
    >
      <Figure title={kind.title} about={kind.unit} height={HEIGHT}>
        <FigureBody>
          <ProfilePlot
            x={points.map(({ t }) => t * step)}
            unit={frame ? '″' : 'px'}
            data={along.data ?? null}
            error={along.error}
            dots
            lines={modelLines(models, (m) => along.models[m]?.model ?? [])}
            onHover={setHover}
            label={`${kind.title} along the cut`}
          />
        </FigureBody>
      </Figure>
      {hover !== null && at && (
        <Readout
          place={[
            `${short(at.t * step)}${frame ? '″' : ' px'} along the cut`,
            pixelPlaceText([at.x, at.y], frame),
          ]}
          models={models}
          compared={along}
          at={(values) => values[hover]}
          unit={kind.unit}
        />
      )}
    </PictureGroup>
  );
}
