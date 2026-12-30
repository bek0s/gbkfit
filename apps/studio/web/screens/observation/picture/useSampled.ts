import { useMemo } from 'react';
import { useRegions } from '@/entities/observation/queries';
import type { InRegions } from '@/entities/observation/regions';
import type { ObservationDraft, Sampling } from '@/shared/api/contract';
import { useLast } from '@/shared/lib/useLast';

// An observation, on the sampling of its data if it takes it from them, and what it
// samples
export interface SampledObservation {
  // null: not read yet
  asked: ObservationDraft | null;
  // As the library said last; undefined: not yet
  sampling: Sampling | undefined;
  // Whether it is of the observation before, while the library describes this one
  isOld: boolean;
}

// Where an observation measures, as its picture needs it. It is as last known
// while the observation has a problem, so that the picture keeps its field.
export interface Sampled {
  // That of the picture: of its data, or a square about its slit, as wide as this
  // is long, which has no pixels
  field: { centre: number[]; size: number[]; pixels: number[] | null } | null;
  slit: Sampling['slit'];
  inRegions: InRegions | null;
  channels: Sampling['channels'];
}

export function useSampled({ asked, sampling, isOld }: SampledObservation): {
  sampled: Sampled;
  // Whether it is not known yet at all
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
