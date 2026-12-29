// What the library says of the setups of a project, as they are edited or saved, and
// of a fitter, and the curves of the galaxies of a setup.
import { queryOptions, useQuery } from '@tanstack/react-query';
import { setupChecksKey } from '@/entities/project/renew';
import { call } from '@/shared/api/client';
import type { Draft, SetupCheck, SetupCurvesRequest, SetupDraft } from '@/shared/api/contract';
import { draftQuery } from '@/shared/api/drafts';
import { useLiveQuery } from '@/shared/api/live';

export const useFitterDescription = (fitter: Draft | null) =>
  useQuery(draftQuery('/descriptions/fitter', fitter));

export const useSetupDescription = (setup: SetupDraft | null) =>
  useQuery(draftQuery('/descriptions/setup', setup));

/** Of a galaxy of it, at the starts of its parameters. */
export const useSetupCurves = (asked: SetupCurvesRequest | null) =>
  useLiveQuery(draftQuery('/renders/setup-curves', asked), asked?.galaxy);

export const setupChecksQuery = (project: string) =>
  queryOptions({
    queryKey: setupChecksKey(project),
    queryFn: async ({ client, queryKey, signal }): Promise<SetupCheck[]> => {
      for (;;) {
        const { checks, nleft } = await call('get', '/setup-checks', {
          query: { project },
          signal,
        });
        if (nleft === 0) return checks;
        // Those left are as they were until they are checked
        const names = new Set(checks.map(({ name }) => name));
        client.setQueryData<SetupCheck[]>(queryKey, (before = []) => [
          ...checks,
          ...before.filter(({ name }) => !names.has(name)),
        ]);
      }
    },
  });

/**
 * Whether a fit of a project can be run, as it is saved (undefined: not known yet).
 * One question asks it of all of them, and is asked again until all are checked.
 */
export const useSetupCheck = (project: string, name: string) =>
  useQuery({
    ...setupChecksQuery(project),
    select: (checks) => checks.find((check) => check.name === name),
  });
