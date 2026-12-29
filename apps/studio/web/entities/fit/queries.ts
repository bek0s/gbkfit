// What the library says of the setups of a project, as they are edited or saved, and
// of a fitter; the curves of the galaxies of a setup, and its recipe to run elsewhere.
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

/** Of a galaxy of it, at the starts of its parameters. */
export const useSetupCurves = (asked: SetupCurvesRequest | null) =>
  useLiveQuery(draftQuery('/renders/setup-curves', asked), asked?.galaxy_index);

/** The recipe of a setup, as it is saved, to be run elsewhere, and the files that it names. */
export const useRecipeExport = (project: string, setup: string) =>
  useQuery({
    queryKey: ['export', project, setup],
    // Asked for anew each time
    gcTime: 0,
    retry: false,
    queryFn: ({ signal }) =>
      call('get', '/exports/{setup}', { signal, path: { setup }, query: { project } }),
  });

/** The address of the zip of that recipe, with the files that it names or without. */
export const recipeExportUrl = (project: string, setup: string, withFiles: boolean): string =>
  tokenUrl('/export-files/{setup}', { path: { setup }, query: { project, with_data: withFiles } });

/** What is wrong with the fits of a project, or why each cannot be run. */
export const SETUP_CHECKS: CheckedFolder<SetupCheck> = {
  folder: 'setups',
  nameOf: ({ setup }) => setup,
  ask: (query, signal) => call('get', '/setup-checks', { query, signal }),
  onScreen: new Set(),
};
