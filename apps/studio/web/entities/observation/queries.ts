// The library's description of an observation without data, and of a noise.
import { useQuery } from '@tanstack/react-query';
import { useDescribed } from '@/entities/piece/described';
import { arrayIn, type Frame } from '@/shared/api/client';
import type { Draft, ObservationDraft, Regions } from '@/shared/api/contract';
import { draftQuery } from '@/shared/api/drafts';
import { NOWHERE, type RegionMap } from './regions';

export const observationDescriptionQuery = (observation: ObservationDraft | null) =>
  draftQuery('/descriptions/observation', observation);

export const useObservationDescription = (observation: ObservationDraft | null) =>
  useDescribed(observationDescriptionQuery(observation));

/** The regions of an observation of data in regions; nothing if the observation is null. */
export const useRegions = (observation: ObservationDraft | null) =>
  useQuery({ ...draftQuery('/renders/regions', observation), select: regionMapOf });

function regionMapOf(drawn: Frame<Regions>): RegionMap {
  const { values, shape } = arrayIn(drawn, 'regions');
  return {
    region: Int32Array.from(values, (one) => (Number.isNaN(one) ? NOWHERE : one)),
    pixels: [shape[1], shape[0]],
    count: drawn.header.nregions,
  };
}

export const useNoiseDescription = (noise: Draft | null) =>
  useDescribed(draftQuery('/descriptions/noise', noise));
