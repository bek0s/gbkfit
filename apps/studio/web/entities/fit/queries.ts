// What the library says of a setup, as it is edited or saved, and of a fitter, and the
// curves of the galaxies of a setup.
import { useQuery } from '@tanstack/react-query';
import type { Draft, SetupCurvesRequest, SetupDraft } from '@/shared/api/contract';
import { draftQuery } from '@/shared/api/drafts';

export const useFitterDescription = (fitter: Draft | null) =>
  useQuery(draftQuery('/descriptions/fitter', fitter));

export const useSetupDescription = (setup: SetupDraft | null) =>
  useQuery(draftQuery('/descriptions/setup', setup));

/** Of a galaxy of it, at the starts of its parameters. */
export const useSetupCurves = (asked: SetupCurvesRequest | null) =>
  useQuery(draftQuery('/renders/setup-curves', asked));
