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

// An observation as its screen edits it: its options, which are saved as a whole, the pieces
// that it names, what the library says of it alone, and where it measures
export function useObservationDraft(project: string, name: string) {
  const edited = useEditedPiece(project, 'observations', name);
  const { options, pieces } = edited;

  // Its PSF, LSF and noise, of the project or given in place
  const named = (folder: string, value: unknown) =>
    typeof value === 'string' && (pieces[folder] ?? []).includes(value) ? value : null;
  const instrument = options ? objectAt(options, 'instrument') : {};
  const psfPiece = usePiece(project, 'psfs', named('psfs', instrument.psf));
  const lsfPiece = usePiece(project, 'lsfs', named('lsfs', instrument.lsf));
  const noisePiece = usePiece(project, 'noise', named('noise', options?.noise));
  const lsfOptions = isObject(instrument.lsf) ? instrument.lsf : lsfPiece.data?.content;

  const alone = options ? { project, content: options } : null;
  const described = useObservationDescription(alone);

  // Of one that takes its sampling from the data of a fit: the first dataset that a fit pairs
  // it with, and the observation on the sampling of it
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

  // Its LSF is drawn on its channels, which widths in channels and Hanning smoothing are of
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
    // The pieces it names, as read
    psfOptions: readOf(psfPiece),
    lsfOptions: readOf(lsfPiece),
    noiseOptions: readOf(noisePiece),
    // The problems that the library finds in it, alone
    problems: described.problems,
    // Its options that the data give, and the dataset of a fit that it is then drawn on
    fromData,
    pair,
    // Its options on the sampling of that dataset, or as they are
    sampled,
    // Where it measures, as the library said last
    measured: { asked: paired ?? alone, sampling, isOld },
    // Its PSF and LSF as drawn, if they are known, and their widths in words
    psf,
    lsf: drawnLsf && { values: drawnLsf.values, step: drawnLsf.channel_width },
    widths: {
      psf: psfText(psf, sampling?.field?.pixel_scale[0] ?? null),
      lsf: drawnLsf && lsfText(drawnLsf.fwhm, channel),
    },
    // Whether it can be drawn: none of its problems is an error, and it has a sampling; null
    // while the problems of the options as they are come, or the sampling of its data
    canDraw:
      !described.isCurrent || isReadingData
        ? null
        : !hasError(described.problems) && (fromData.length === 0 || onData !== undefined),
    // Why one that takes its sampling from the data has none to be drawn on
    unsampled:
      fromData.length === 0 || onData || isReadingData
        ? null
        : givenByData.error
          ? `${pair?.dataset}: ${givenByData.error.message}`
          : 'No pixels of its own, and no fit with a dataset',
  };
}

// The options of a piece that an observation names: undefined while it is read, null if it
// cannot be (not in the project, or unreadable: the problems of the observation say why)
function readOf(query: { data?: Piece; isLoading: boolean }): Options | null | undefined {
  return query.isLoading ? undefined : (query.data?.content ?? null);
}
