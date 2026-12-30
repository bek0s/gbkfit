// The spectra of the data and the models of a cube, at a pixel or of the galaxy. Those of the
// galaxy are over the pixels where the data have signal, or, without data, over the whole field.
import { MOMENTS_SNR } from '@/entities/dataset/moments';
import { skyText } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import { type Pixel } from '@/shared/map/pixels';
import { IconButton } from '@/shared/ui/button/IconButton';
import { ClearIcon } from '@/shared/ui/icons/icons';
import type { Compared } from '../compared';
import { cubeOf, pixelText, type BoardModel } from '../models';
import type { Spectrum } from '../reads';
import type { Field } from '../state';
import { SpectraFigure } from './SpectraFigure';

export function CubeSpectra({
  models,
  spectra,
  npixels,
  failed,
  pixel,
  onWhole,
  channel,
  onChannel,
  frame,
  height,
}: {
  models: BoardModel[];
  spectra: Compared<Spectrum>;
  // The number of pixels in the spectrum of the galaxy
  npixels?: number;
  failed?: string;
  // Null for the spectrum of the galaxy, which `onWhole` shows again
  pixel: Pixel | null;
  onWhole: () => void;
  channel: number;
  onChannel: (channel: number) => void;
  frame: Field['frame'];
  height: number;
}) {
  const item = cubeOf(models[0]);
  const unit = unitText(item.unit);
  const hasData = item.kinds.includes('data');
  const shared = { models, item, spectra, failed, channel, onPick: onChannel, height };
  if (pixel) {
    return (
      <SpectraFigure
        {...shared}
        title={pixelText(pixel)}
        about={[frame && skyText(pixel, frame), unit].filter(Boolean).join(', ')}
        beside={
          <IconButton size="small" label="The whole galaxy (Esc)" onClick={onWhole}>
            <ClearIcon />
          </IconButton>
        }
        label="The spectrum of the pixel"
      />
    );
  }
  const about =
    npixels === 0 ? `no signal above ${MOMENTS_SNR}σ` : ['sum', unit].filter(Boolean).join(', ');
  const hint = npixels
    ? `Over the ${npixels} pixels where the data are above ${MOMENTS_SNR}σ`
    : undefined;
  return (
    <SpectraFigure
      {...shared}
      title={hasData ? 'Whole galaxy' : 'Whole field'}
      about={<span title={hint}>{about}</span>}
      label={`The spectrum of ${hasData ? 'the galaxy' : 'the field'}`}
    />
  );
}
