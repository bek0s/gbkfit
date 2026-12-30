// What the server computes for the setups of a project: the descriptions of setups and fitters, the
// curves of the galaxies, and the recipe to run on another computer.
import { useQuery } from '@tanstack/react-query';
import type { CheckedFolder } from '@/entities/piece/checks';
import { useDescribed } from '@/entities/piece/described';
import { call, tokenUrl } from '@/shared/api/client';
import type { Draft, SetupCheck, SetupCurvesRequest, SetupDraft } from '@/shared/api/contract';
import { draftQuery } from '@/shared/api/drafts';
import { useLiveQuery } from '@/shared/api/live';

export const useFitterDescription = (fitter: Draft | null) =>
  useDescribed(draftQuery('/descriptions/fitter', fitter));

export const useSetupDescription = (setup: SetupDraft | null) =>
  useQuery(draftQuery('/descriptions/setup', setup));

/** The curves of a galaxy of a setup at the start values. */
export const useSetupCurves = (asked: SetupCurvesRequest | null) =>
  useLiveQuery(draftQuery('/renders/setup-curves', asked), asked?.galaxy_index);

/** The recipe of a saved setup to run on another computer, and the files that it names. */
export const useRecipeExport = (project: string, setup: string) =>
  useQuery({
    queryKey: ['export', project, setup],
    // The recipe is read again each time
    gcTime: 0,
    retry: false,
    queryFn: ({ signal }) =>
      call('get', '/exports/{setup}', { signal, path: { setup }, query: { project } }),
  });

/** The URL of a zip file with the recipe, with or without the data files. */
export const recipeExportUrl = (project: string, setup: string, withFiles: boolean): string =>
  tokenUrl('/export-files/{setup}', { path: { setup }, query: { project, with_data: withFiles } });

/** The problems of the fits of a project, and why a fit cannot be run. */
export const SETUP_CHECKS: CheckedFolder<SetupCheck> = {
  folder: 'setups',
  nameOf: ({ setup }) => setup,
  ask: (query, signal) => call('get', '/setup-checks', { query, signal }),
  onScreen: new Set(),
};
