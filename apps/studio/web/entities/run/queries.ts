// The runs of the fits of a project, as the events of the server keep them
// (see app/stream.ts), and what is done with them. An answer and an event
// can cross: so each list has an order, of the count of the server, and an
// event that is not newer than the list changes nothing.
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

/** The highest order that an event has told, by project. */
const heard = new Map<string, number>();

/** How often a list older than what the events told is asked for again. */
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

// What follows is given to each that shows it as that changes, not as any run does

/** The runs of a project, by fit and number (undefined: not known yet). */
export const useRuns = (project: string): AnyRun[] | undefined =>
  useQuery({ ...runsQuery(project), select: runsIn }).data;

const runsIn = ({ runs }: Runs) => runs;

/** The runs of a fit of a project, the oldest first (undefined: not known yet). */
export const useRunsOf = (project: string, setup: string): AnyRun[] | undefined =>
  useQuery({
    ...runsQuery(project),
    select: ({ runs }) => runs.filter((run) => run.setup === setup),
  }).data;

/** The state of the latest run of each fit of a project, of those that do not wait. */
export const useLatestStates = (project: string): Partial<Record<string, AnyRun['state']>> =>
  useQuery({ ...runsQuery(project), select: latestStatesIn }).data ?? NO_STATES;

const NO_STATES = {};
const latestStatesIn = ({ runs }: Runs) =>
  Object.fromEntries(
    runs.filter(({ state }) => state !== 'queued').map(({ setup, state }) => [setup, state]),
  );

/**
 * A run that changed, or is new: it is so in the list of its project, by whose
 * order it is read again.
 */
export function runChanged(client: QueryClient, run: AnyRun): void {
  change(client, run.project, run.order, (runs) =>
    runs.some((one) => one.id === run.id)
      ? runs.map((one) => (one.id === run.id ? run : one))
      : [...runs, run].sort(byNumber),
  );
}

/**
 * A run that is gone: what was read of it goes too (the next run of its fit
 * can have its number). The comparisons that it left were written in: the
 * project is told of too.
 */
export function runDeleted(
  client: QueryClient,
  { project, run_id: runId, order }: RunDeleted,
): void {
  change(client, project, order, (runs) => runs.filter((one) => one.id !== runId));
  client.removeQueries({ queryKey: ['run', runId] });
}

/**
 * A fit has another name, and its runs with it, or is deleted with them
 * (to: null): so they are at once, and are asked for again.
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
 * A report of a run that runs: it is no change of the list, and goes to those
 * before it; the first of one that goes on makes them old.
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
 * What is read of a run, whose order says that its files changed, stays until it
 * is read again (null: no run, or none that can be read, asks nothing).
 */
const ofRun = (run: AnyRun | null, what: string) => ({
  queryKey: ['run', run?.id ?? '', what, run && orderOf(run)] as const,
  enabled: run !== null && orderOf(run) !== null,
  placeholderData: <Read>(before?: Read, query?: { queryKey: readonly unknown[] }) =>
    query?.queryKey[1] === run?.id ? before : undefined,
});

/** The order of a run (null: it cannot be read). */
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

/** The same of several runs, in their order. */
export function useRunDetails(runs: AnyRun[]) {
  return useQueries({ queries: runs.map(detailQuery) });
}

/** The reports of a run since it started, which the events add to. */
export function useRunProgress(run: AnyRun | null) {
  return useQuery({
    ...ofRun(run, 'progress'),
    queryFn: ({ signal }) =>
      call('get', '/runs/{run_id}/progress', { path: { run_id: run!.id }, signal }),
  });
}

/** The text of the recipe of a run, as it ran or is to run (null: of one without). */
export function useRunRecipe(run: AnyRun | null) {
  return useQuery({
    ...ofRun(run, 'recipe'),
    queryFn: ({ signal }) =>
      call('get', '/runs/{run_id}/recipe', { path: { run_id: run!.id }, signal }),
  });
}

/**
 * The light of a run at its best fit, through each of so many of its
 * observations, in their order; none until ready.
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
 * The curves of a galaxy of a run (by its index) at its best fit, with their bands,
 * and the scales of its mass (null: of no run).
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

/** Those of a galaxy of each of several runs, in their order. */
export const useRunCurves = (runs: AnyRun[], galaxyIndex = 0) =>
  useQueries({ queries: runs.map((run) => curvesQuery(run, galaxyIndex)) });

/** Those of each of so many galaxies of a run. */
export const useCurvesOfGalaxies = (run: AnyRun | null, count: number) =>
  useQueries({
    queries: Array.from({ length: count }, (_, galaxyIndex) => curvesQuery(run, galaxyIndex)),
  });

/** How often the log of a run that goes is read (ms). */
const LOG_EVERY = 3000;

/** The log of a run, of which only what is new is read as it grows. */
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
 * The samples of the posterior of a run that has one, by the names of its
 * free values, all of equal weight.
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

/** Whether a key is that of what changed since a run. */
export function isComparedWith(queryKey: readonly unknown[], runId: string): boolean {
  const [kind, , , since] = queryKey as ReturnType<typeof changesKey>;
  return kind === 'recipe-changes' && since === runId;
}

/**
 * What changed in the recipe of a fit, as it is saved, since a run (null: of
 * none), as it ran or is to run; asked for again with another version of
 * the pieces that the fit names.
 */
export function useRecipeChanges(
  project: string,
  setup: string,
  since: string | null,
  version: string,
) {
  return useQuery({
    queryKey: changesKey(project, setup, since, version),
    // (one that cannot be read cannot be compared)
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

/** Run a fit as it is saved now; resolves to its run, which waits for its turn. */
export function useStartRun(project: string) {
  return useMutation({
    mutationFn: (setup: string) =>
      call('post', '/runs', { body: { request_id: newId(), project, setup } }),
  });
}

/** Stop a run that waits or runs, or pause it; or end the pause of one. */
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

/** Go on with a run that ended before its fit did. */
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
