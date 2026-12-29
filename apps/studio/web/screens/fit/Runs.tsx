// The runs of a fit: those of its setup (see the server's ProjectRun),
// whoever started them, and its jobs that wait or run (a job that runs
// writes its run), oldest first; of each, its state, its result in a few
// numbers, what changed in its recipe since another, what stops it, what
// resumes one that stopped, and what deletes it.
import { upperFirst } from '@mantine/hooks';
import { useEffect, useMemo } from 'react';
import {
  useDeleteRun,
  useFitterKinds,
  useJobs,
  usePiece,
  useProject,
  useRecipeChanges,
  useRunningPaths,
  useRunProductTexts,
  useSchema,
  useStopJob,
  useStopRun,
  useSubmitJob,
} from '../../api/queries';
import { useComparing } from '../../components/comparison';
import { isObject } from '../../components/schema';
import { Button, Named } from '../../components/ui/basics';
import { Dialog } from '../../components/ui/overlays';
import { NamedList } from '../../shell/BlockMenu';
import { useOlder } from '../../shell/Notices';
import { changeTexts, type ChangeTexts } from './changes';
import { warnedText, warningsOf, type FitResult, type FitWarning } from './result';

type Job = NonNullable<ReturnType<typeof useJobs>['data']>[number];
type ProjectRun = NonNullable<ReturnType<typeof useProject>['data']>['runs'][number];

export interface RunEntry {
  // (its folder, or the id of its job before it has a run)
  key: string;
  // (its number, or what it waits for)
  title: string;
  // (the setup of the fit, and the number and the folder of the run)
  setup: string;
  number: number | null;
  run: string | null;
  // (the last job of the server that made it or resumed it, if one did;
  // and whether it is running, whoever started it)
  job: Job | null;
  isRunning: boolean;
}

// Whether a run waits, starts or is running
export function isGoing({ job, isRunning }: RunEntry): boolean {
  return isRunning || job?.state === 'queued' || job?.state === 'running';
}

// The result of a fit, as its run keeps it (fit/result.json), in a few
// words: of its best solution, its χ² reduced, its BIC and the number of
// data values that these count; what is wrong with it (see warningsOf);
// and its fitter
export interface FitResultGlance {
  chi2: number | null;
  bic: number | null;
  ndata: number | null;
  warnings: FitWarning[];
  // (the type of its fitter)
  fitter: string | null;
}

// Whether a fit converged, by its result
export function hasConverged({ warnings }: FitResultGlance): boolean {
  return !warnings.some(({ kind }) => kind === 'not_converged');
}

// The result of a run of a fit in a few numbers (see FitResultGlance);
// null before it has one, undefined until read
export function useResultGlance(run: string | null): FitResultGlance | null | undefined {
  const [glance] = useResultGlances(run === null ? [] : [run]);
  return run === null ? null : glance;
}

// The results of runs of fits in a few numbers, in their order (see
// FitResultGlance; null for one without a result yet, undefined until
// read)
export function useResultGlances(runs: string[]): (FitResultGlance | null | undefined)[] {
  const texts = useRunProductTexts(runs, 'fit_result');
  // (a new list each time; as JSON, one not read would be the same as none)
  const textsKey = texts.map(String).join('\n');
  return useMemo(
    () =>
      texts.map((text) => {
        try {
          if (!text) return text === undefined ? undefined : null;
          const result = JSON.parse(text) as FitResult & { fitter?: { type?: string } };
          const best = result.solutions[0];
          return {
            chi2: best?.reduced_chi2 ?? null,
            bic: best?.bic ?? null,
            ndata: best?.nresiduals ?? null,
            warnings: warningsOf(result),
            fitter: result.fitter?.type ?? null,
          };
        } catch {
          return null;
        }
      }),
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- as the texts change, not their list
    [textsKey],
  );
}

// The runs of a fit of a project (its setup, by name, and its file
// relative to the workspace), oldest first
export function useFitRuns(project: string, name: string, path: string): RunEntry[] {
  const runs = useProject(project).data?.runs;
  const jobs = useJobs().data;
  const running = useRunningPaths();
  return useMemo(
    () => runsOf(runs ?? [], jobs ?? [], running, name, path),
    [runs, jobs, running, name, path],
  );
}

// The same, of the runs of its project, the jobs of the server and the
// folders of the runs that are running
export function runsOf(
  runs: ProjectRun[],
  jobs: Job[],
  running: string[],
  name: string,
  path: string,
): RunEntry[] {
  const mine = jobs.filter((job) => job.task === 'fit' && job.options.config === path);
  // (of a run, the last that made it or resumed it)
  const jobOf = (run: string) =>
    jobs.findLast(
      (job) =>
        (job.task === 'fit' && job.run === run) ||
        (job.task === 'resume' && job.options.output_dir === run),
    ) ?? null;
  // (in the order of their numbers, as the server lists them)
  const entries: RunEntry[] = runs
    .filter((run) => run.setup === name)
    .map((run) => ({
      key: run.path,
      title: `#${run.number}`,
      setup: name,
      number: run.number,
      run: run.path,
      job: jobOf(run.path),
      isRunning: running.includes(run.path),
    }));
  for (const job of mine) {
    if (job.run !== null && entries.some((entry) => entry.run === job.run)) continue;
    if (job.state !== 'queued' && job.state !== 'running') continue;
    entries.push({
      key: job.id,
      title: 'Waiting',
      setup: name,
      number: null,
      run: job.run,
      job,
      isRunning: false,
    });
  }
  return entries;
}

// The texts of what changed in the recipe of a run, or of a setup (their
// paths), since a run (see useRecipeChanges); null until known
export function useChangeTexts(
  path: string | null,
  since: string | null,
  version?: string,
): ChangeTexts | null {
  const changes = useRecipeChanges(path, since, version).data;
  const schema = useSchema().data;
  return useMemo(
    () => (changes && schema ? changeTexts(changes, schema) : null),
    [changes, schema],
  );
}

// What the runs of a fit share is its data and its model: these sections of
// its recipe (the others can differ)
const SHARED = [
  'datasets',
  'galaxies',
  'lenses',
  'observations',
  'seen',
  'likelihoods',
  'depth_order',
];

export interface SharedChanges {
  // (the name of the run whose data and model the next ones have)
  since: string;
  // What changed in them since, as short texts
  changed: string[];
}

// The last run of a fit (its path) that has a result, or that waits or
// runs, and what changed since in the data and the model that its next runs
// would have (null: it has no such run)
export function useSharedChanges(
  project: string,
  path: string,
  entries: RunEntry[],
): SharedChanges | null {
  const results = useResultGlances(entries.map((entry) => entry.run ?? ''));
  const last = entries.findLast((entry, i) => results[i] !== null || isGoing(entry));
  // (the pieces that it names change too)
  const version = JSON.stringify(useProject(project).data?.modified ?? {});
  const changes = useRecipeChanges(path, last?.key ?? null, version).data;
  const schema = useSchema().data;
  return useMemo(() => {
    if (!last) return null;
    const shared = changes?.filter((change) => SHARED.includes(String(change.path[0]))) ?? [];
    return {
      since: nameOf(last).toLowerCase(),
      changed: shared.length > 0 && schema ? changeTexts(shared, schema).short : [],
    };
  }, [last, changes, schema]);
}

// A run by its number, or that it waits for one
export function nameOf({ number }: RunEntry): string {
  return number === null ? 'Run' : `Run ${number}`;
}

// The state of a run, as a word and a sign (never colour alone): of its
// job while it waits or runs, or if it failed before its end, which its
// manifest cannot say if it was killed; else of its manifest; of one that
// is done with something wrong, what (warning: all of it, in lines)
export function runState(
  entry: RunEntry,
  status: string | undefined,
  result: FitResultGlance | null | undefined,
): { word: string; sign: string; state: string; warning: string | null } {
  const ofJob = entry.job?.state;
  const state =
    ofJob === 'queued' || ofJob === 'running' || (ofJob === 'failed' && status !== 'complete')
      ? ofJob
      : (status ?? ofJob ?? 'unknown');
  const signs: Record<string, [string, string]> = {
    queued: ['Waiting', '◌'],
    running: ['Running', '●'],
    complete: ['Done', '✓'],
    paused: ['Paused', '❚❚'],
    stopped: ['Stopped', '■'],
    interrupted: ['Stopped', '■'],
    failed: ['Failed', '✕'],
    cancelled: ['Cancelled', '✕'],
  };
  const [word, sign] = signs[state] ?? [state, '·'];
  const warnings = state === 'complete' ? (result?.warnings ?? []) : [];
  const warned = warnedText(warnings);
  return warned === null
    ? { word, sign, state, warning: null }
    : {
        word: upperFirst(warned),
        sign: '!',
        state: 'warned',
        warning: warnings.map(({ message }) => message).join('\n'),
      };
}

// The sign of the state of a run, in its colour, with what it says on
// hover: its word (or what is wrong with it) and what is said of it
export function RunSign({
  word,
  sign,
  state,
  warning,
  note,
}: ReturnType<typeof runState> & { note?: string | null }) {
  return (
    <span
      className="run-state-sign"
      role="img"
      data-state={state}
      aria-label={word}
      title={[warning ?? word, note].filter(Boolean).join('\n')}
    >
      {sign}
    </span>
  );
}

type Products = { kind?: unknown; path?: unknown }[];

// Whether a run (null: none) that ends before it is done can go on from
// there, by the log of its evaluations. That of a least-squares fit cannot
// take the place of its evaluations: only its bootstrap goes on.
export function useCanGoOn(run: string | null, products: Products): boolean {
  const older = useOlder();
  const of = (kind: string) => products.find((p) => p.kind === kind);
  const logged = run !== null && !older && of('evaluations') !== undefined;
  const config = of('config');
  const recipe = usePiece(logged && config ? `${run}/${String(config.path)}` : null).data;
  const kinds = useFitterKinds().data;
  if (!logged || kinds === undefined || !isObject(recipe) || !isObject(recipe.fitter)) return false;
  const { fitter } = recipe;
  // (of a fitter that runs another, that of the other)
  const types = [fitter.type, isObject(fitter.local) ? fitter.local.type : undefined];
  const residuals = kinds.some(
    (kind) => types.includes(kind.type) && kind.needs.includes('residuals'),
  );
  return !residuals || of('bootstrap_log') !== undefined;
}

// What stops a run, or pauses it (null: it does not wait or run), and
// whether it was asked to; of one that is not running yet, its job
export function useStop(
  entry: RunEntry | null,
): { onStop: (pause?: boolean) => void; isAsked: boolean; error: Error | null } | null {
  const run = useStopRun();
  const job = useStopJob();
  const isRunning = entry?.isRunning === true;
  const { reset } = run;
  // (once it stopped, it can go on, and be stopped again)
  useEffect(() => {
    if (!isRunning) reset();
  }, [isRunning, reset]);
  if (entry === null || !isGoing(entry)) return null;
  const { isIdle, error } = isRunning ? run : job;
  return {
    onStop: (pause = false) =>
      isRunning ? run.mutate({ run: entry.run!, pause }) : job.mutate(entry.job!.id),
    isAsked: !isIdle && error === null,
    error,
  };
}

// What resumes a run that was paused, stopped before its end or failed
// (null: it cannot, or is not one)
export function useResume(
  run: string | null,
  state: string,
  products: Products,
): { onResume: () => void; isPending: boolean; error: Error | null } | null {
  const submit = useSubmitJob();
  const ended = ['paused', 'stopped', 'interrupted', 'failed'].includes(state);
  const canGoOn = useCanGoOn(ended ? run : null, products);
  if (!canGoOn || run === null) return null;
  return {
    onResume: () => submit.mutate({ task: 'resume', options: { output_dir: run }, preview: false }),
    isPending: submit.isPending,
    error: submit.error,
  };
}

// What deletes a run, once it is confirmed: the comparisons that compare it
// lose it
export function DeleteRunDialog({
  project,
  entry,
  onClose,
  onDeleted,
}: {
  project: string;
  entry: RunEntry & { run: string };
  onClose: () => void;
  onDeleted: () => void;
}) {
  const remove = useDeleteRun(project);
  const comparing = useComparing(project, [entry.run]);
  return (
    <Dialog
      title={
        <>
          Delete run {entry.number} of <Named>{entry.setup}</Named>?
        </>
      }
      onClose={onClose}
    >
      <div className="dialog-form">
        {comparing.length > 0 && (
          <p>
            Compared in <NamedList names={comparing.map((block) => block.name)} />
          </p>
        )}
        {remove.error && <p className="error">{remove.error.message}</p>}
        <div className="dialog-actions">
          <Button onClick={onClose}>Cancel</Button>
          <Button
            kind="danger"
            disabled={remove.isPending}
            onClick={() => remove.mutate(entry.run, { onSuccess: onDeleted })}
          >
            Delete
          </Button>
        </div>
      </div>
    </Dialog>
  );
}
