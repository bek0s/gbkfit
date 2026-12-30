import { useMemo } from 'react';
import { useDatasetSampling } from '@/entities/dataset/queries';
import { withSampling } from '@/entities/observation/otherKind';
import { useObservationDescription } from '@/entities/observation/queries';
import { usePiece } from '@/entities/piece/queries';
import { useProject } from '@/entities/project/queries';
import { useLsfDrawing } from '@/entities/response/queries';
import { ellipseOf } from '@/entities/response/widths';
import { useEditedPiece } from '@/features/drafts/useEditedPiece';
import type { Piece } from '@/shared/api/contract';
import { isObject, objectAt, textAt, type Options } from '@/shared/lib/options';
import { hasError } from '@/shared/lib/problems';
import { KMS } from '@/shared/lib/units';
import { lsfText, psfText } from './sheet/widthText';

// The state of the screen of an observation: the options, the pieces that they name, the
// description by the library, and the sampling
export function useObservationDraft(project: string, name: string) {
  const edited = useEditedPiece(project, 'observations', name);
  const { options, pieces } = edited;

  // The PSF, the LSF and the noise, from a piece or from the options of the observation
  const named = (folder: string, value: unknown) =>
    typeof value === 'string' && (pieces[folder] ?? []).includes(value) ? value : null;
  const instrument = options ? objectAt(options, 'instrument') : {};
  const psfPiece = usePiece(project, 'psfs', named('psfs', instrument.psf));
  const lsfPiece = usePiece(project, 'lsfs', named('lsfs', instrument.lsf));
  const noisePiece = usePiece(project, 'noise', named('noise', options?.noise));
  const lsfOptions = isObject(instrument.lsf) ? instrument.lsf : lsfPiece.data?.content;

  const alone = options ? { project, content: options } : null;
  const described = useObservationDescription(alone);

  // An observation can take its sampling from data. `pair` is then the first dataset that a fit
  // pairs with it, and `sampled` has the options with the sampling of this dataset.
  const pairs = useProject(project).data?.pairs;
  const fromData = described.data?.from_data ?? [];
  const pair = (fromData.length > 0 && pairs?.find((each) => each.observation === name)) || null;
  const givenByData = useDatasetSampling(
    pair ? { project, dataset: pair.dataset, type: String(options?.type ?? '') } : null,
  );
  const onData = pair ? givenByData.data?.sampling : undefined;
  const sampled = useMemo(
    () => (options && onData ? withSampling(options, onData) : options),
    [options, onData],
  );
  const paired = alone && pair ? { ...alone, dataset: pair.dataset } : null;
  const ofPair = useObservationDescription(paired);
  const { data: { sampling } = {}, isPlaceholderData: isOld } = pair ? ofPair : described;
  const isReadingData = pair !== null && givenByData.isPending;

  // The LSF is drawn for these channels, because widths in pixels and a Hanning smoothing depend on
  // them
  const channel = sampling?.channels ? Math.abs(sampling.channels.width) : null;
  const lsf = useLsfDrawing(
    lsfOptions
      ? {
          project,
          content: lsfOptions,
          rest: textAt(objectAt(options ?? {}, 'spectral'), 'rest'),
          unit: KMS,
          data_channel_width: channel,
        }
      : null,
  ).data;
  const psfWidth = described.data?.psf?.width;
  const psf = instrument.psf != null && psfWidth ? ellipseOf(psfWidth) : null;
  const drawnLsf = instrument.lsf != null && lsf ? lsf : null;

  return {
    edited,
    instrument,
    // The options of the pieces that the observation names (see readOf)
    psfOptions: readOf(psfPiece),
    lsfOptions: readOf(lsfPiece),
    noiseOptions: readOf(noisePiece),
    // The problems of the observation without a dataset
    problems: described.problems,
    // The names of the options that come from data, and the pair of the observation with a dataset
    fromData,
    pair,
    // The options with the sampling of the dataset, or unchanged without a pair
    sampled,
    // The last known sampling, and the observation that it was asked for
    measured: { asked: paired ?? alone, sampling, isOld },
    // The PSF and the LSF for the picture, null if they are not known, and the texts for their
    // widths
    psf,
    lsf: drawnLsf && { values: drawnLsf.values, step: drawnLsf.channel_width },
    widths: {
      psf: psfText(psf, sampling?.field?.pixel_scale[0] ?? null),
      lsf: drawnLsf && lsfText(drawnLsf.fwhm, channel),
    },
    // Whether the observation can be drawn, i.e. it has no error and has a sampling. null while the
    // problems of the newest options or the sampling of the data are not known.
    canDraw:
      !described.isCurrent || isReadingData
        ? null
        : !hasError(described.problems) && (fromData.length === 0 || onData !== undefined),
    // Why there is no sampling, if the observation takes it from data
    unsampled:
      fromData.length === 0 || onData || isReadingData
        ? null
        : givenByData.error
          ? `${pair?.dataset}: ${givenByData.error.message}`
          : 'No pixels of its own, and no fit with a dataset',
  };
}

// The options of a piece that an observation names. They are undefined while the piece is read, and
// null if it does not exist or cannot be read. The problems of the observation then say why.
function readOf(query: { data?: Piece; isLoading: boolean }): Options | null | undefined {
  return query.isLoading ? undefined : (query.data?.content ?? null);
}
