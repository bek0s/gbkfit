// The runs of the fits of a project, and their changes. The events of the server keep the lists up
// to date (see app/stream.ts). An answer and an event can arrive in the wrong order. Therefore each
// list has an order, a number that the server counts up, and an event that is not newer than the
// list changes nothing.
import {
  queryOptions,
  skipToken,
  useMutation,
  useQueries,
  useQuery,
  type QueryClient,
} from '@tanstack/react-query';
import { call } from '@/shared/api/client';
import type {
  AnyRun,
  Log,
  ProgressChanged,
  ProgressHistory,
  RunDeleted,
  Runs,
} from '@/shared/api/contract';
import { newId } from '@/shared/lib/ids';
import { joined } from './log';
import { grown } from './progress';
import { isGoing, withProgress } from './states';

/** The highest order that an event has had, by project. */
const heard = new Map<string, number>();

/** How many times a list is read again if it is older than the last event. */
const TRIES = 5;

export const runsQuery = (project: string) =>
  queryOptions({
    queryKey: ['runs', project] as const,
    queryFn: async ({ signal }): Promise<Runs> => {
      for (let tried = 1; ; tried++) {
        const runs = await call('get', '/runs', { query: { project }, signal });
        if (runs.order >= (heard.get(project) ?? 0) || tried === TRIES) return runs;
      }
    },
  });

// The hooks below select a part of the list, so that a component is drawn again only when its part
// changes

/** The runs of a project, by fit and number; undefined until they are read. */
export const useRuns = (project: string): AnyRun[] | undefined =>
  useQuery({ ...runsQuery(project), select: runsIn }).data;

const runsIn = ({ runs }: Runs) => runs;

/** The runs of a fit, the oldest first; undefined until they are read. */
export const useRunsOf = (project: string, setup: string): AnyRun[] | undefined =>
  useQuery({
    ...runsQuery(project),
    select: ({ runs }) => runs.filter((run) => run.setup === setup),
  }).data;

/** The state of the latest run of each fit. Waiting runs do not count. */
export const useLatestStates = (project: string): Partial<Record<string, AnyRun['state']>> =>
  useQuery({ ...runsQuery(project), select: latestStatesIn }).data ?? NO_STATES;

const NO_STATES = {};
const latestStatesIn = ({ runs }: Runs) =>
  Object.fromEntries(
    runs.filter(({ state }) => state !== 'queued').map(({ setup, state }) => [setup, state]),
  );

/** Put a new or changed run into the list of its project. */
export function runChanged(client: QueryClient, run: AnyRun): void {
  change(client, run.project, run.order, (runs) =>
    runs.some((one) => one.id === run.id)
      ? runs.map((one) => (one.id === run.id ? run : one))
      : [...runs, run].sort(byNumber),
  );
}

/**
 * Remove a deleted run from the list, with everything that was read of it, because the next run of
 * the fit can get its number. The server also changes the comparisons that name the run, and sends
 * an event for the project.
 */
export function runDeleted(
  client: QueryClient,
  { project, run_id: runId, order }: RunDeleted,
): void {
  change(client, project, order, (runs) => runs.filter((one) => one.id !== runId));
  client.removeQueries({ queryKey: ['run', runId] });
}

/**
 * The runs of a fit after the fit was renamed, or deleted with its runs if `to` is null. The list
 * is changed at once and then read again.
 */
export function fitMoved(
  client: QueryClient,
  project: string,
  from: string,
  to: string | null,
): void {
  const { queryKey } = runsQuery(project);
  const moved = (run: AnyRun): AnyRun[] => {
    if (run.setup !== from) return [run];
    if (to === null) return [];
    const folder = run.id.slice(0, -`${from}/${run.number}`.length);
    return [{ ...run, setup: to, id: `${folder}${to}/${run.number}` }];
  };
  client.setQueryData(queryKey, (list) => list && { ...list, runs: list.runs.flatMap(moved) });
  void client.invalidateQueries({ queryKey });
}

/**
 * Add a report to the progress of a run. The order of the list of runs stays. When the first report
 * of a started run comes, all reports are read again, because the known ones can be from before a
 * resume.
 */
export function runProgressed(client: QueryClient, event: ProgressChanged): void {
  const { queryKey } = runsQuery(event.project);
  const known = client.getQueryData(queryKey)?.runs.find(({ id }) => id === event.run_id);
  const history = { queryKey: ['run', event.run_id, 'progress'] };
  if (known !== undefined && 'progress' in known && known.progress === null)
    void client.invalidateQueries(history);
  else
    client.setQueriesData<ProgressHistory>(
      history,
      (before) => before && grown(before, event.progress),
    );
  client.setQueryData(
    queryKey,
    (list) => list && { ...list, runs: withProgress(list.runs, event) },
  );
}

function change(
  client: QueryClient,
  project: string,
  order: number,
  changed: (runs: AnyRun[]) => AnyRun[],
): void {
  heard.set(project, Math.max(order, heard.get(project) ?? 0));
  client.setQueryData(runsQuery(project).queryKey, (list) =>
    list && order > list.order ? { order, runs: changed(list.runs) } : list,
  );
}

/**
 * A query for a part of a run. The order of the run is in the key, so the part is read again when
 * the files of the run have changed, and the old answer stays until then. Nothing is read if the
 * run is null or cannot be read.
 */
const ofRun = (run: AnyRun | null, what: string) => ({
  queryKey: ['run', run?.id ?? '', what, run && orderOf(run)] as const,
  enabled: run !== null && orderOf(run) !== null,
  placeholderData: <Read>(before?: Read, query?: { queryKey: readonly unknown[] }) =>
    query?.queryKey[1] === run?.id ? before : undefined,
});

/** The order of a run; null if the run cannot be read. */
const orderOf = (run: AnyRun) => (run.state === 'unreadable' ? null : run.order);

const detailQuery = (run: AnyRun | null) =>
  queryOptions({
    ...ofRun(run, 'detail'),
    queryFn: ({ signal }) => call('get', '/runs/{run_id}', { path: { run_id: run!.id }, signal }),
  });

/** A run with its recipe and its result. */
export function useRunDetail(run: AnyRun | null) {
  return useQuery(detailQuery(run));
}

/** Several runs with their recipes and results, in the order of the runs. */
export function useRunDetails(runs: AnyRun[]) {
  return useQueries({ queries: runs.map(detailQuery) });
}

/** The progress of a run since it started. The events add new reports to it. */
export function useRunProgress(run: AnyRun | null) {
  return useQuery({
    ...ofRun(run, 'progress'),
    queryFn: ({ signal }) =>
      call('get', '/runs/{run_id}/progress', { path: { run_id: run!.id }, signal }),
  });
}

/** The text of the recipe of a run; null if the run has none. */
export function useRunRecipe(run: AnyRun | null) {
  return useQuery({
    ...ofRun(run, 'recipe'),
    queryFn: ({ signal }) =>
      call('get', '/runs/{run_id}/recipe', { path: { run_id: run!.id }, signal }),
  });
}

/**
 * The light of the best fit of a run in each of its observations, in their order. Nothing is read
 * until `isReady`.
 */
export function useRunLight(run: AnyRun, observations: number, isReady: boolean) {
  const { queryKey, enabled, placeholderData } = ofRun(run, 'light');
  return useQueries({
    queries: Array.from({ length: observations }, (_, observationIndex) => ({
      queryKey: [...queryKey, observationIndex],
      enabled: enabled && isReady,
      placeholderData,
      retry: false,
      queryFn: ({ signal }: { signal: AbortSignal }) =>
        call('get', '/runs/{run_id}/light', {
          path: { run_id: run.id },
          query: { observation_index: observationIndex },
          signal,
        }),
    })),
  });
}

/**
 * The curves of a galaxy of a run at the best fit, with their bands and the scales of the mass.
 * Nothing is read if the run is null.
 */
const curvesQuery = (run: AnyRun | null, galaxyIndex: number) => {
  const { queryKey, enabled } = ofRun(run, 'curves');
  return queryOptions({
    queryKey: [...queryKey, galaxyIndex],
    enabled,
    retry: false,
    queryFn: ({ signal }) =>
      call('get', '/runs/{run_id}/curves', {
        path: { run_id: run!.id },
        query: { galaxy_index: galaxyIndex },
        signal,
      }),
  });
};

/** The curves of the galaxy with this index, for each of several runs. */
export const useRunCurves = (runs: AnyRun[], galaxyIndex = 0) =>
  useQueries({ queries: runs.map((run) => curvesQuery(run, galaxyIndex)) });

/** The curves of each galaxy of a run. */
export const useCurvesOfGalaxies = (run: AnyRun | null, count: number) =>
  useQueries({
    queries: Array.from({ length: count }, (_, galaxyIndex) => curvesQuery(run, galaxyIndex)),
  });

/** The log of a running fit is read again after this time (ms). */
const LOG_EVERY = 3000;

/** The log of a run. When it grows, only the new part is read. */
export function useRunLog(run: AnyRun) {
  return useQuery({
    ...ofRun(run, 'log'),
    refetchInterval: isGoing(run) ? LOG_EVERY : false,
    queryFn: async ({ client, queryKey, signal }): Promise<Log> => {
      const before = client.getQueryData<Log>(queryKey);
      const next = await call('get', '/runs/{run_id}/log', {
        path: { run_id: run.id },
        query: { after: before?.end ?? 0 },
        signal,
      });
      return before === undefined ? next : joined(before, next);
    },
  });
}

/**
 * The samples of the posterior of a run by the names of the free values. All samples have the same
 * weight.
 */
export function useRunPosterior(run: AnyRun) {
  return useQuery({
    ...ofRun(run, 'posterior'),
    structuralSharing: false,
    queryFn: async ({ signal }) => {
      const { header, arrays } = await call('get', '/runs/{run_id}/posterior', {
        path: { run_id: run.id },
        signal,
      });
      const { names, nsamples } = header;
      const samples = arrays.get('samples')!;
      return new Map(
        names.map((name, i) => [name, samples.subarray(i * nsamples, (i + 1) * nsamples)]),
      );
    },
  });
}

const byNumber = (a: AnyRun, b: AnyRun) =>
  a.setup === b.setup ? a.number - b.number : a.setup < b.setup ? -1 : 1;

const changesKey = (project: string, setup: string, since: string | null, version: string) =>
  ['recipe-changes', project, setup, since, version] as const;

/** Whether a key belongs to the changes since a run. */
export function isComparedWith(queryKey: readonly unknown[], runId: string): boolean {
  const [kind, , , since] = queryKey as ReturnType<typeof changesKey>;
  return kind === 'recipe-changes' && since === runId;
}

/**
 * The changes of the saved recipe of a fit since a run. `version` stands for the versions of all
 * pieces that the fit names, so the changes are read again when a piece changes. Nothing is read if
 * `since` is null.
 */
export function useRecipeChanges(
  project: string,
  setup: string,
  since: string | null,
  version: string,
) {
  return useQuery({
    queryKey: changesKey(project, setup, since, version),
    // If the recipe cannot be read, another attempt does not help
    retry: false,
    queryFn:
      since === null
        ? skipToken
        : async ({ signal }) => {
            const body = {
              of: { kind: 'setup', project, setup },
              since: { kind: 'run', run_id: since },
            } as const;
            return (await call('post', '/recipe-changes', { signal, body })).changes;
          },
  });
}

/**
 * Start a run of a fit as it is saved now. The call resolves to the run, which waits for its turn.
 */
export function useStartRun(project: string) {
  return useMutation({
    mutationFn: (setup: string) =>
      call('post', '/runs', { body: { request_id: newId(), project, setup } }),
  });
}

/** Stop or pause a run. A paused run is stopped for good. */
export function useStopRun() {
  return useMutation({
    mutationFn: async ({ runId, isPause = false }: { runId: string; isPause?: boolean }) => {
      await call('post', '/runs/{run_id}/stop', {
        path: { run_id: runId },
        body: { is_pause: isPause },
      });
    },
  });
}

/** Resume a run that ended before its fit was complete. */
export function useResumeRun() {
  return useMutation({
    mutationFn: (runId: string) =>
      call('post', '/runs/{run_id}/resume', { path: { run_id: runId } }),
  });
}

/** Delete a run that has ended, with its files. */
export function useDeleteRun() {
  return useMutation({
    mutationFn: async (runId: string) => {
      await call('delete', '/runs/{run_id}', { path: { run_id: runId } });
    },
  });
}
