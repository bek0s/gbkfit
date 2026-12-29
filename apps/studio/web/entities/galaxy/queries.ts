// What the library says of a galaxy.
import { useQuery } from '@tanstack/react-query';
import type { Draft, GalaxyDraft } from '@/shared/api/contract';
import { draftQuery } from '@/shared/api/drafts';

export const useGalaxyDescription = (galaxy: Draft | null) =>
  useQuery(draftQuery('/descriptions/galaxy', galaxy));

/** Its problems at the values of its parameters. */
export const useGalaxyValuesDescription = (galaxy: GalaxyDraft | null) =>
  useQuery(draftQuery('/descriptions/galaxy-values', galaxy));
