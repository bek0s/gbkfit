import { useMemo } from 'react';
import { inRegionsOf, type InRegions } from '@/entities/observation/regions';
import type { ObservationSampling } from '@/shared/api/queries';
import { useLast } from '@/shared/lib/useLast';

// Where an observation measures, as its picture needs it. It is as last known
// while the observation has a problem, so that the picture keeps its field.
export interface Sampled {
  // That of the picture: of its data, or a square about its slit, as wide as this
  // is long, which has no pixels
  field: { centre: number[]; size: number[]; pixels: number[] | null } | null;
  slit: ObservationSampling['slit'];
  inRegions: InRegions | null;
  channels: ObservationSampling['channels'];
}

export function useSampled(sampling: ObservationSampling | undefined): Sampled {
  const field = useLast(useMemo(() => fieldOf(sampling), [sampling])) ?? null;
  const inRegions = useLast(useMemo(() => inRegionsOf(sampling), [sampling])) ?? null;
  const slit = useLast(sampling?.slit ?? undefined) ?? null;
  const channels = useLast(sampling?.channels ?? undefined) ?? null;
  return useMemo(() => ({ field, slit, inRegions, channels }), [field, slit, inRegions, channels]);
}

function fieldOf(sampling: ObservationSampling | undefined): Sampled['field'] | undefined {
  const { field, slit } = sampling ?? {};
  if (field) return field;
  return slit ? { centre: slit.centre, size: [slit.length, slit.length], pixels: null } : undefined;
}
