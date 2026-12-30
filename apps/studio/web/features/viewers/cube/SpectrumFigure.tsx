// The spectrum under the map of a cube: that of the pixel under the pointer, of the picked pixel,
// or the sum over the selection or the whole cube. A click, or a drag of the grip, chooses the
// channel of the map. A drag on the plot selects a band of channels. The wheel zooms about the
// pointer.
import type { ReactNode } from 'react';
import { unitText } from '@/shared/lib/units';
import { BandEdges, ChannelGrip, ChannelLine } from '@/shared/plot/ChannelMarks';
import { SpectrumPlot } from '@/shared/plot/SpectrumPlot';
import type { Band } from '@/shared/plot/channels';
import { IconButton } from '@/shared/ui/button/IconButton';
import { ClearIcon, ZoomSelectionIcon, ZoomWholeIcon } from '@/shared/ui/icons/icons';
import { Failure } from '@/shared/ui/state/Note';
import { Figure } from '@/shared/ui/view/Figure';
import type { SpectrumOfCube } from '../reads';
import type { ChannelTexts } from './channels';
import type { SpectrumRange } from './SpectrumDisplay';
import styles from './SpectrumFigure.module.css';
import type { SpectrumWindow } from './useSpectrumWindow';

export function SpectrumFigure({
  title,
  about,
  onClearPixel,
  spectrum,
  error,
  texts,
  channel,
  onChannel,
  band,
  onBand,
  crop,
  window,
  range,
}: {
  title: ReactNode;
  about: string;
  // Undefined if no pixel is picked, or while the pointer is on another one
  onClearPixel?: () => void;
  spectrum: SpectrumOfCube | undefined;
  error: Error | null;
  texts: ChannelTexts;
  channel: number;
  onChannel: (channel: number) => void;
  // The selected channels; null if none are selected
  band: Band | null;
  onBand: (band: Band | null) => void;
  // The channels that the crop of the dataset keeps, which are marked; null for all
  crop: Band | null;
  window: SpectrumWindow;
  range: SpectrumRange;
}) {
  const showWhole = () => {
    window.whole();
    range.setAuto(true);
  };
  return (
    <Figure
      className={styles.figure}
      title={title}
      about={about}
      end={
        <>
          <IconButton
            size="small"
            label="Zoom to the selected channels (the wheel zooms about the pointer)"
            disabled={band === null}
            onClick={() => band && window.zoomTo(band)}
          >
            <ZoomSelectionIcon />
          </IconButton>
          <IconButton
            size="small"
            label="The whole spectrum, and its values"
            disabled={window.shown === null && range.isAuto}
            onClick={showWhole}
          >
            <ZoomWholeIcon />
          </IconButton>
        </>
      }
      beside={
        <>
          {onClearPixel && (
            <IconButton size="small" label="Clear the pixel picked (Esc)" onClick={onClearPixel}>
              <ClearIcon />
            </IconButton>
          )}
          {band !== null && (
            <>
              <span title="The channels selected on the spectrum">{texts.band(band)}</span>
              <IconButton
                size="small"
                label="Clear the channels (Esc)"
                onClick={() => onBand(null)}
              >
                <ClearIcon />
              </IconButton>
            </>
          )}
        </>
      }
    >
      {error && <Failure>{error.message}</Failure>}
      {spectrum && (
        <SpectrumPlot
          values={spectrum.values}
          spectral={spectrum.spectral}
          unit={unitText(spectrum.unit)}
          band={band}
          onPick={onChannel}
          menu={(at) => [
            ...(band
              ? [{ label: 'Zoom to the selected channels', onClick: () => window.zoomTo(band) }]
              : []),
            ...(window.shown
              ? [
                  { label: 'Zoom out', onClick: () => window.zoomAt(at, 0.5) },
                  { label: 'The whole spectrum', onClick: showWhole },
                ]
              : []),
          ]}
          onSelect={onBand}
          onZoom={window.zoomAt}
          shown={window.shown}
          limits={range.limits}
          marks={
            <>
              {crop && <BandEdges band={crop} />}
              <ChannelLine channel={channel} />
            </>
          }
        >
          <ChannelGrip
            channel={channel}
            text={texts.coordinate(channel) ?? `channel ${channel}`}
            onScrub={onChannel}
            onReveal={window.reveal}
          />
        </SpectrumPlot>
      )}
    </Figure>
  );
}
