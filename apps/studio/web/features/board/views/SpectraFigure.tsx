// A figure of the spectra of the data and the models. The bar at the foot of the page gives the
// values at the channel under the pointer.
import { useState, type ReactNode } from 'react';
import { channelsOf } from '@/entities/evaluation/items';
import type { EvaluatedItem } from '@/shared/api/contract';
import { unitText } from '@/shared/lib/units';
import { ProfilePlot } from '@/shared/plot/ProfilePlot';
import { Failure } from '@/shared/ui/state/Note';
import { Waiting } from '@/shared/ui/state/Waiting';
import { Figure, FigureBody } from '@/shared/ui/view/Figure';
import { isRead, type Compared } from '../compared';
import { modelLines } from '../lines';
import { channelTextOf, type BoardModel } from '../models';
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
  // The item of the spectra
  item: EvaluatedItem;
  spectra: Compared<Spectrum>;
  failed?: string;
  title: string;
  about: ReactNode;
  beside?: ReactNode;
  height: number;
  label: string;
  // The place of the spectra. The readout gives it before the channel.
  place?: string[];
  // The channel that is marked. `onPick` chooses another.
  channel?: number;
  onPick?: (channel: number) => void;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const { spectral_axis: axis } = models[0].evaluated;
  const isDrawn = isRead(spectra, item);
  return (
    <Figure title={title} about={about} beside={beside} height={height}>
      <FigureBody>
        {failed ? (
          <Failure>{failed}</Failure>
        ) : isDrawn ? (
          <ProfilePlot
            x={axis?.values ?? Array.from({ length: channelsOf(item) }, (_, i) => i)}
            unit={axis ? unitText(axis.unit) : 'channel'}
            data={spectra.data ?? null}
            error={spectra.error}
            lines={modelLines(models, (m) => spectra.models[m].model!)}
            channel={channel}
            onPick={onPick}
            onHover={setHover}
            label={label}
          />
        ) : (
          <Waiting />
        )}
      </FigureBody>
      {hover !== null && isDrawn && (
        <Readout
          place={[...place, channelTextOf(models[0], hover, place.length ? 'channel' : 'Channel')]}
          models={models}
          compared={spectra}
          at={(spectrum) => spectrum[hover]}
          unit={unitText(item.unit)}
        />
      )}
    </Figure>
  );
}
