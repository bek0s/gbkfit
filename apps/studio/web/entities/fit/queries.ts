// What the library says of a setup, as it is edited or saved, and of a fitter.
import { useQuery } from '@tanstack/react-query';
import type { Draft, SetupDraft } from '@/shared/api/contract';
import { draftQuery } from '@/shared/api/drafts';

export const useFitterDescription = (fitter: Draft | null) =>
  useQuery(draftQuery('/descriptions/fitter', fitter));

export const useSetupDescription = (setup: SetupDraft | null) =>
  useQuery(draftQuery('/descriptions/setup', setup));
