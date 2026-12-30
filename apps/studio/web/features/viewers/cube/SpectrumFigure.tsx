// The spectrum of a cube under its map: of the pixel hovered or picked, or else
// the sum of the pixels of the selection or of the cube. A click on it, or a
// drag of its grip, shows a channel, a drag selects a band, and the wheel zooms
// about the pointer.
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
  // Undefined: no pixel is picked, or another is hovered
  onClearPixel?: () => void;
  spectrum: SpectrumOfCube | undefined;
  error: Error | null;
  texts: ChannelTexts;
  channel: number;
  onChannel: (channel: number) => void;
  // The channels selected (null: none)
  band: Band | null;
  onBand: (band: Band | null) => void;
  // Those that a crop of the dataset keeps, marked (null: all)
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
