// The runs of a fit: those of its setup (see the server's ProjectRun),
// and its jobs that wait or run (a job that runs writes its run);
// as a strip, oldest first, with the next run at its end. A run shows
// what it is (its state, when it started and ran), what stops it while it
// runs, its log (followed while it runs), and its recipe as it ran.
import { useMemo, useState } from 'react';
import { useFileText, useJobProgress, useJobs, useProject, useRun, useRunProductTexts, useSchema, useStopJob } from '../../api/queries';
import { duration, significant, when } from '../../components/format';
import { titleOf, type Defs } from '../../components/SchemaForm';
import { Button } from '../../components/ui/basics';
import { Segments } from '../../components/ui/inputs';
import { CompareRunsMenu } from '../compare/CompareRunsMenu';
import { LiveView } from './Live';
import { ResultView } from './Results';

type Job = NonNullable<ReturnType<typeof useJobs>['data']>[number];

export interface RunEntry {
  // (its folder, or the id of its job before it has a run)
  key: string;
  // (its number, or what it waits for)
  title: string;
  // (the setup of the fit, and the number and the folder of the run)
  setup: string;
  number: number | null;
  run: string | null;
  job: Job | null;
}

// The result of a fit, as its run keeps it (fit/result.json): of its best
// solution, its χ² reduced and BIC; whether the fitter says it succeeded,
// and why not; and its fitter
export interface FitResultGlance {
  chi2: number | null;
  bic: number | null;
  success: boolean;
  message: string;
  // (the type of its fitter)
  fitter: string | null;
}

// The result of a run of a fit in a few numbers (see FitResultGlance);
// none before it has one
export function useResultGlance(run: string | null): FitResultGlance | null {
  return useResultGlances(run === null ? [] : [run])[0] ?? null;
}

// The results of runs of fits in a few numbers, in their order (see
// FitResultGlance; null for one without a result yet)
export function useResultGlances(runs: string[]): (FitResultGlance | null)[] {
  const texts = useRunProductTexts(runs, 'fit_result');
  return useMemo(
    () =>
      texts.map((text) => {
        try {
          if (!text) return null;
          const result = JSON.parse(text) as { solutions: { reduced_chi2: number | null; bic: number | null }[]; success: boolean; message: string; fitter?: { type?: string } };
          return { chi2: result.solutions[0]?.reduced_chi2 ?? null, bic: result.solutions[0]?.bic ?? null, success: result.success, message: result.message, fitter: result.fitter?.type ?? null };
        } catch {
          return null;
        }
      }),
    // (as the texts change: a new list each time)
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [JSON.stringify(texts)],
  );
}

// The runs of a fit of a project (its setup, by name, and its file
// relative to the workspace), oldest first
export function useFitRuns(project: string, name: string, path: string): RunEntry[] {
  const runs = useProject(project).data?.runs ?? [];
  const jobs = useJobs().data ?? [];
  return useMemo(() => {
    const mine = jobs.filter((job) => job.task === 'fit' && job.options.config === path);
    // (in the order of their numbers, as the server lists them)
    const entries: RunEntry[] = runs
      .filter((run) => run.setup === name)
      .map((run) => ({ key: run.path, title: `#${run.number}`, setup: name, number: run.number, run: run.path, job: mine.findLast((job) => job.run === run.path) ?? null }));
    for (const job of mine) {
      if (job.run !== null && entries.some((entry) => entry.run === job.run)) continue;
      if (job.state !== 'queued' && job.state !== 'running') continue;
      entries.push({ key: job.id, title: 'Waiting', setup: name, number: null, run: job.run, job });
    }
    return entries;
  }, [runs, jobs, name, path]);
}

// The state of a run, as a word and a sign (never colour alone): of its
// job while it waits or runs, else of its manifest
export function runState(entry: RunEntry, status: string | undefined): { word: string; sign: string; state: string } {
  const state = entry.job && (entry.job.state === 'queued' || entry.job.state === 'running') ? entry.job.state : (status ?? entry.job?.state ?? 'unknown');
  const signs: Record<string, [string, string]> = {
    queued: ['Waiting', '◌'],
    running: ['Running', '●'],
    complete: ['Done', '✓'],
    stopped: ['Stopped', '■'],
    interrupted: ['Interrupted', '■'],
    failed: ['Failed', '✕'],
    cancelled: ['Cancelled', '✕'],
  };
  const [word, sign] = signs[state] ?? [state, '·'];
  return { word, sign, state };
}

export function RunCard({ entry, current, onOpen }: { entry: RunEntry; current: boolean; onOpen: () => void }) {
  const manifest = useRun(entry.run).data;
  const { word, sign, state } = runState(entry, manifest?.status);
  const result = useResultGlance(entry.run);
  const defs = useSchema().data?.$defs as Defs | undefined;
  const progress = useJobProgress(state === 'running' ? (entry.job?.id ?? null) : null).data;
  const created = manifest?.created ?? entry.job?.created ?? null;
  // (what it gave, or how far it is, or how it ended)
  const glance =
    result && result.chi2 !== null
      ? `χ²ᵣ ${significant(result.chi2, 3)}${result.fitter ? ` · ${titleOf(defs, 'fitter', result.fitter)}` : ''}`
      : state === 'running' && progress?.total
        ? `running · ${Math.floor((100 * (progress.done ?? 0)) / progress.total)}%`
        : state === 'stopped' && manifest
          ? `stopped after ${duration((Date.parse(manifest.updated) - Date.parse(manifest.created)) / 1000)}`
          : word.toLowerCase();
  return (
    <li>
      <button aria-current={current || undefined} onClick={onOpen}>
        <span className="fx-strip-top">
          <span className="fx-state" data-state={state} title={word}>
            <span className="fx-state-sign">{sign}</span>
          </span>
          <span className="fx-strip-title">{entry.title}</span>
        </span>
        <span className="fx-strip-glance">{glance}</span>
        <span className="fx-strip-glance">{created ? when(created) : ' '}</span>
      </button>
    </li>
  );
}

// A run: its state and times, Stop while it runs, and its result (see
// Results), its log, or its recipe as it ran
export function RunPage({ project, entry, onStarts }: { project: string; entry: RunEntry; onStarts: (values: Record<string, number>) => void }) {
  const manifest = useRun(entry.run).data;
  const stop = useStopJob();
  const { word, state } = runState(entry, manifest?.status);
  const running = state === 'running' || state === 'queued';
  const products = manifest?.products ?? [];
  const [chosen, setTab] = useState<'result' | 'log' | 'recipe' | null>(null);
  // (the result, once there is one; else the log)
  const tab = chosen ?? (products.some((p) => p.kind === 'fit_result') || running ? 'result' : 'log');
  const productPath = (kind: string) => {
    const product = products.find((p) => p.kind === kind);
    return product && entry.run ? `${entry.run}/${String(product.path)}` : null;
  };
  const logPath = productPath('log');
  const log = useFileText(tab === 'log' ? logPath : null, running ? 3000 : false, manifest?.updated);
  const recipe = useFileText(tab === 'recipe' ? productPath('config') : null);
  const shown = tab === 'log' ? log : recipe;
  return (
    <>
      <div className="fx-run-head">
        <div className="fx-run-what">
          <span className="fx-overline">Run {entry.title}</span>
          <span className="fx-run-title">
            {word}
            {manifest ? ` · started ${when(manifest.created)}` : ''}
            {manifest && !running ? ` · ended ${when(manifest.updated)}` : ''}
          </span>
        </div>
        <Segments
          label="What of the run"
          value={tab}
          onChange={setTab}
          items={[
            { value: 'result', label: running ? 'Live' : 'Result' },
            { value: 'log', label: 'Log' },
            { value: 'recipe', label: 'Its recipe' },
          ]}
        />
        <span className="fx-right">
          {running && entry.job && (
            <Button kind="small" disabled={stop.isPending} title="Ends the run: a fit keeps its best values so far" onClick={() => stop.mutate(entry.job!.id)}>
              Stop
            </Button>
          )}
          {entry.run && state === 'complete' && <CompareRunsMenu project={project} run={entry.run} setup={entry.setup} />}
          {entry.run && <span className="fx-faint fx-small fx-run-folder">{entry.run}</span>}
        </span>
      </div>
      <div className="fx-scroll">
        {entry.job?.state === 'failed' && entry.job.output && <pre className="fx-log fx-log-error">{entry.job.output}</pre>}
        {state === 'queued' ? (
          <p className="ob-text">It waits for a free place on the server; it runs as the runs before it end.</p>
        ) : tab === 'result' ? (
          running ? <LiveView path={productPath('progress')} version={manifest?.updated ?? ''} /> : entry.run && <ResultView run={entry.run} name={`${entry.setup.replace(/\//g, '-')}-run${entry.number}`} products={products as { kind: string; path: string; ids?: Record<string, string> }[]} onStarts={onStarts} />
        ) : shown.error ? (
          <p className="error">{shown.error.message}</p>
        ) : shown.data !== undefined ? (
          <pre className="fx-log">{shown.data || '(empty)'}</pre>
        ) : (tab === 'log' ? logPath : productPath('config')) === null ? (
          <p className="ob-text">{tab === 'log' ? 'The run has no log yet.' : 'The run has no recipe yet.'}</p>
        ) : (
          <p className="ob-text">Reading…</p>
        )}
      </div>
    </>
  );
}
