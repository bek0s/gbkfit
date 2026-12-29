// The spectra of the data and the models, in a figure of a height; what they
// are at the channel under the pointer is in the bar at the foot of the page.
import { useState, type ReactNode } from 'react';
import { short } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { ProfilePlot } from '@/shared/plot/ProfilePlot';
import { Failure } from '@/shared/ui/state/Note';
import { Waiting } from '@/shared/ui/state/Waiting';
import { FigureTitle } from '@/shared/ui/view/FigureTitle';
import { isRead, type Compared } from '../compared';
import { linesOf } from '../lines';
import type { BoardModel, ItemArrays } from '../models';
import type { Spectrum } from '../reads';
import { Readout } from '../Readout';

export function SpectraFigure({
  models,
  item,
  spectra,
  failed,
  title,
  about,
  beside,
  height,
  label,
  place = [],
  channel,
  onPick,
}: {
  models: BoardModel[];
  // What the spectra are of
  item: ItemArrays;
  spectra: Compared<Spectrum>;
  failed?: string;
  title: string;
  about: ReactNode;
  beside?: ReactNode;
  height: number;
  label: string;
  // Where they are, as the readout says it before the channel
  place?: string[];
  // The channel marked, and what picks another
  channel?: number;
  onPick?: (channel: number) => void;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const velocities = models[0].observed.velocities ?? null;
  const isDrawn = isRead(spectra, item);
  const channelText = (at: number) =>
    velocities ? `${short(velocities[at])} km/s` : `${place.length ? 'channel' : 'Channel'} ${at}`;
  return (
    <figure className="board-figure" style={{ height }}>
      <FigureTitle title={title} about={about}>
        {beside}
      </FigureTitle>
      <div className="board-plot">
        {failed ? (
          <Failure>{failed}</Failure>
        ) : isDrawn ? (
          <ProfilePlot
            x={velocities ?? Array.from({ length: item.model.shape.at(-1)! }, (_, i) => i)}
            unit={velocities ? 'km/s' : 'channel'}
            data={spectra.data ?? null}
            error={spectra.error}
            lines={linesOf(models, (m) => spectra.models[m].model!)}
            channel={channel}
            onPick={onPick}
            onHover={setHover}
            label={label}
          />
        ) : (
          <Waiting />
        )}
      </div>
      {hover !== null && isDrawn && (
        <Readout
          place={[...place, channelText(hover)]}
          models={models}
          compared={spectra}
          at={(spectrum) => spectrum[hover]}
          unit={unitText(item.model.unit)}
        />
      )}
    </figure>
  );
}
