import { useMemo } from 'react';
import { useRegions } from '@/entities/observation/queries';
import type { InRegions } from '@/entities/observation/regions';
import type { ObservationDraft, Sampling } from '@/shared/api/contract';
import { useLast } from '@/shared/lib/useLast';

// An observation and its sampling. The sampling comes from a dataset if the observation takes it
// from data.
export interface SampledObservation {
  // null until the observation is read
  asked: ObservationDraft | null;
  // The last known sampling; undefined if it was never known
  sampling: Sampling | undefined;
  // Whether the sampling is still that of the options before
  isOld: boolean;
}

// The sampling of an observation for its picture. While the observation has a problem, this is the
// last known sampling, so that the picture keeps its field.
export interface Sampled {
  // The field of the picture (arcsec). For a slit, it is a square around the slit that is as wide
  // as the slit is long, and has no pixels.
  field: { centre: number[]; size: number[]; pixels: number[] | null } | null;
  slit: Sampling['slit'];
  inRegions: InRegions | null;
  channels: Sampling['channels'];
}

export function useSampled({ asked, sampling, isOld }: SampledObservation): {
  sampled: Sampled;
  // Whether the sampling was not known yet at any time
  isReading: boolean;
} {
  const isInRegions = sampling?.nregions != null;
  const regions = useRegions(isInRegions && !isOld ? asked : null);
  const isKnown =
    sampling !== undefined &&
    fieldOf(sampling) !== null &&
    (!isInRegions || (regions.data !== undefined && !regions.isPlaceholderData));
  const last = useLast(
    useMemo(
      () => (isKnown ? { sampling, regions: isInRegions ? regions.data : undefined } : undefined),
      [isKnown, sampling, isInRegions, regions.data],
    ),
  );
  const sampled = useMemo(() => {
    const { field = null, slit = null, channels = null } = last?.sampling ?? {};
    const inRegions = last?.regions &&
      field && {
        ...last.regions,
        finer: last.regions.pixels[0] / field.nx,
      };
    return { field: fieldOf(last?.sampling), slit, inRegions: inRegions ?? null, channels };
  }, [last]);
  const isDrawingRegions = isInRegions && regions.data === undefined && !regions.isError;
  return { sampled, isReading: sampling === undefined || isDrawingRegions };
}

function fieldOf(sampling: Sampling | undefined): Sampled['field'] {
  const { field, slit } = sampling ?? {};
  if (field)
    return {
      centre: field.centre,
      size: [field.width, field.height],
      pixels: [field.nx, field.ny],
    };
  return slit ? { centre: slit.centre, size: [slit.length, slit.length], pixels: null } : null;
}
