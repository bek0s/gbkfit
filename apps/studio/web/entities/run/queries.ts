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
import { isOfRun } from '@/entities/evaluation/queries';
import { runsKey } from '@/entities/project/renew';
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
    queryKey: runsKey(project),
    queryFn: async ({ signal }): Promise<Runs> => {
      for (let tried = 1; ; tried++) {
        const runs = await call('get', '/runs', { query: { project }, signal });
        if (runs.order >= (heard.get(project) ?? 0) || tried === TRIES) return runs;
      }
    },
  });

/** The runs of a project, by fit and number (undefined: not known yet). */
export function useRuns(project: string): AnyRun[] | undefined {
  return useQuery(runsQuery(project)).data?.runs;
}

/** The runs of a fit of a project, the oldest first (undefined: not known yet). */
export function useRunsOf(project: string, setup: string): AnyRun[] | undefined {
  return useRuns(project)?.filter((run) => run.setup === setup);
}

/**
 * A run that changed, or is new: it is so in the list of its project, by whose
 * order it is read again; and, once it has ended, what is made of its best fit
 * is made again (one that went on has another).
 */
export function runChanged(client: QueryClient, run: AnyRun): void {
  change(client, run.project, run.order, (runs) =>
    runs.some((one) => one.run === run.run)
      ? runs.map((one) => (one.run === run.run ? run : one))
      : [...runs, run].sort(byNumber),
  );
  if (!isGoing(run)) void client.invalidateQueries({ predicate: madeOf(run.run) });
}

/**
 * A run that is gone: what was read of it goes too (the next run of its fit
 * can have its number). The comparisons that it left were written in: the
 * project is told of too.
 */
export function runDeleted(client: QueryClient, { project, run, order }: RunDeleted): void {
  change(client, project, order, (runs) => runs.filter((one) => one.run !== run));
  client.removeQueries({ queryKey: ['run', run] });
  client.removeQueries({ predicate: madeOf(run) });
}

// Whether what was asked for is made of a run (e.g. its model), not read of it
const madeOf =
  (run: string) =>
  ({ queryKey }: { queryKey: readonly unknown[] }) => {
    const [kind, ...of] = queryKey;
    return isOfRun(queryKey, run) || (kind !== 'run' && of.includes(run));
  };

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
    const folder = run.run.slice(0, -`${from}/${run.number}`.length);
    return [{ ...run, setup: to, run: `${folder}${to}/${run.number}` }];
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
  const known = client.getQueryData(queryKey)?.runs.find(({ run }) => run === event.run);
  const history = { queryKey: ['run', event.run, 'progress'] };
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
  queryKey: ['run', run?.run ?? '', what, run && orderOf(run)] as const,
  enabled: run !== null && orderOf(run) !== null,
  placeholderData: <Read>(before?: Read, query?: { queryKey: readonly unknown[] }) =>
    query?.queryKey[1] === run?.run ? before : undefined,
});

/** The order of a run (null: it cannot be read). */
const orderOf = (run: AnyRun) => (run.state === 'unreadable' ? null : run.order);

const detailQuery = (run: AnyRun | null) =>
  queryOptions({
    ...ofRun(run, 'detail'),
    queryFn: ({ signal }) => call('get', '/runs/{run}', { path: { run: run!.run }, signal }),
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
      call('get', '/runs/{run}/progress', { path: { run: run!.run }, signal }),
  });
}

/** The text of the recipe of a run, as it ran or is to run (null: of one without). */
export function useRunRecipe(run: AnyRun | null) {
  return useQuery({
    ...ofRun(run, 'recipe'),
    queryFn: ({ signal }) => call('get', '/runs/{run}/recipe', { path: { run: run!.run }, signal }),
  });
}

/**
 * The light of a run at its best fit, through each of so many of its
 * observations, in their order; none until ready.
 */
export function useRunLight(run: AnyRun, observations: number, isReady: boolean) {
  const { queryKey, enabled, placeholderData } = ofRun(run, 'light');
  return useQueries({
    queries: Array.from({ length: observations }, (_, observation) => ({
      queryKey: [...queryKey, observation],
      enabled: enabled && isReady,
      placeholderData,
      retry: false,
      queryFn: ({ signal }: { signal: AbortSignal }) =>
        call('get', '/runs/{run}/light', {
          path: { run: run.run },
          query: { observation },
          signal,
        }),
    })),
  });
}

/**
 * The curves of a galaxy of a run (by its index) at its best fit, with their bands,
 * and the scales of its mass (null: of no run).
 */
const curvesQuery = (run: AnyRun | null, galaxy: number) => {
  const { queryKey, enabled } = ofRun(run, 'curves');
  return queryOptions({
    queryKey: [...queryKey, galaxy],
    enabled,
    retry: false,
    queryFn: ({ signal }) =>
      call('get', '/runs/{run}/curves', { path: { run: run!.run }, query: { galaxy }, signal }),
  });
};

/** Those of a galaxy of each of several runs, in their order. */
export const useRunCurves = (runs: AnyRun[], galaxy = 0) =>
  useQueries({ queries: runs.map((run) => curvesQuery(run, galaxy)) });

/** Those of each of so many galaxies of a run. */
export const useCurvesOfGalaxies = (run: AnyRun | null, count: number) =>
  useQueries({
    queries: Array.from({ length: count }, (_, galaxy) => curvesQuery(run, galaxy)),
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
      const next = await call('get', '/runs/{run}/log', {
        path: { run: run.run },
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
      const { header, arrays } = await call('get', '/runs/{run}/posterior', {
        path: { run: run.run },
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
    queryKey: ['recipe-changes', project, setup, since, version],
    // (one that cannot be read cannot be compared)
    retry: false,
    queryFn:
      since === null
        ? skipToken
        : async ({ signal }) => {
            const body = {
              of: { kind: 'setup', project, setup },
              since: { kind: 'run', run: since },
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
    mutationFn: async ({ run, pause = false }: { run: string; pause?: boolean }) => {
      await call('post', '/runs/{run}/stop', { path: { run }, body: { pause } });
    },
  });
}

/** Go on with a run that ended before its fit did. */
export function useResumeRun() {
  return useMutation({
    mutationFn: (run: string) => call('post', '/runs/{run}/resume', { path: { run } }),
  });
}

/** Delete a run that has ended, with its files. */
export function useDeleteRun() {
  return useMutation({
    mutationFn: async (run: string) => {
      await call('delete', '/runs/{run}', { path: { run } });
    },
  });
}
