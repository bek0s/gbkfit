// The view of the spectra of the regions of an observation on a board (see
// Board): a plot of each, some at a time if they are many, from the one
// whose number is typed.
import { useState } from 'react';
import { short } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { ProfilePlot } from '@/shared/plot/ProfilePlot';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { Waiting } from '@/shared/ui/state/Waiting';
import { FigureTitle } from '@/shared/ui/view/FigureTitle';
import { Stepper, ToolValue } from '@/shared/ui/view/ToolBar';
import { useArrays } from './MapViews';
import { linesOf } from './lines';
import { picturedOf } from './model';
import { BoardBar, BoardBody, BoardReadout, captionOf, type ViewProps } from './parts';

// The most plots at once, the least width of one and its height with its
// name (px)
const MOST = 12;
const LEAST = 340;
const HEIGHT = 250;

export function RegionsView({ models, several, marks, onMarks }: ViewProps) {
  const items = models.map((model) => model.items[0]);
  const [first] = items;
  const [nregions, nchannels] = first.model.shape;
  const unit = unitText(first.model.unit);
  const velocities = models[0].observed.velocities ?? null;
  const [data, error, ...values] = useArrays(
    [first.data, first.error, ...items.map((item) => item.model)],
    picturedOf(models),
  );
  const [hover, setHover] = useState<{ region: number; channel: number } | null>(null);
  const start = Math.min(marks.region, nregions - 1);
  const showFrom = (region: number) =>
    onMarks({ region: Math.min(Math.max(region, 0), nregions - 1) });
  const shown = Array.from({ length: Math.min(nregions - start, MOST) }, (_, k) => start + k);
  const spectrumOf = (array: Float32Array, region: number) =>
    Array.from({ length: nchannels }, (_, c) =>
      Number.isFinite(array[c * nregions + region]) ? array[c * nregions + region] : null,
    );
  const at = (array: Float32Array | undefined) =>
    array && hover ? array[hover.channel * nregions + hover.region] : undefined;
  const isRead = values.every(Boolean) && (data || !first.data) && (error || !first.error);
  return (
    <>
      <BoardBar>
        {nregions > MOST && (
          <Stepper
            text={
              <ToolValue>
                Regions
                <NumberInput
                  value={start + 1}
                  label="The number of the first region shown"
                  settled
                  onChange={(number) => showFrom(Math.round(number) - 1)}
                />
                to {start + shown.length} of {nregions}
              </ToolValue>
            }
            before="The regions before"
            after="The regions after"
            onBefore={start > 0 ? () => showFrom(start - MOST) : undefined}
            onAfter={start + MOST < nregions ? () => showFrom(start + MOST) : undefined}
          />
        )}
      </BoardBar>
      <BoardBody rolls caption={captionOf(models, several, false, false)}>
        {() => (
          <div
            className="board-regions"
            style={{ gridTemplateColumns: `repeat(auto-fill, minmax(min(100%, ${LEAST}px), 1fr))` }}
          >
            {shown.map((region) => (
              <figure key={region} className="board-figure" style={{ height: HEIGHT }}>
                <FigureTitle title={`Region ${region + 1}`} about={unit} />
                <div className="board-plot">
                  {isRead ? (
                    <ProfilePlot
                      x={velocities ?? Array.from({ length: nchannels }, (_, i) => i)}
                      unit={velocities ? 'km/s' : 'channel'}
                      data={data ? spectrumOf(data, region) : null}
                      error={error && spectrumOf(error, region)}
                      lines={linesOf(models, (m) => spectrumOf(values[m]!, region))}
                      onHover={(channel) => setHover(channel === null ? null : { region, channel })}
                      label={`The spectrum of region ${region + 1}`}
                    />
                  ) : (
                    <Waiting />
                  )}
                </div>
              </figure>
            ))}
          </div>
        )}
      </BoardBody>
      {hover && (
        <BoardReadout
          place={[
            `Region ${hover.region + 1}`,
            velocities ? `${short(velocities[hover.channel])} km/s` : `channel ${hover.channel}`,
          ]}
          data={first.data && (at(data) ?? NaN)}
          error={at(error)}
          models={models.map((model, m) => ({ model, value: at(values[m]) }))}
          unit={unit}
        />
      )}
    </>
  );
}
