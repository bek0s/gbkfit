// The runs of a fit: those of its setup (see the server's ProjectRun),
// and its jobs that wait or run (a job that runs writes its run);
// as a strip, oldest first, with the next run at its end. A run shows
// what it is (its state, when it started and ran, what changed in its
// recipe since the run before), what stops it while it runs, and what
// resumes it from there, its log (followed while it runs), and its recipe
// as it ran.
import { upperFirst } from '@mantine/hooks';
import { useMemo, useRef, useState } from 'react';
import { useDeleteRun, useFileText, useFitterKinds, useJobProgress, useJobs, usePiece, useProject, useRecipeChanges, useRun, useRunProductTexts, useSchema, useStopJob, useSubmitJob } from '../../api/queries';
import { runFileName, useComparing } from '../../components/comparison';
import { duration, significant, when, whenBriefly } from '../../components/format';
import { isObject, titleOf, type Defs } from '../../components/schema';
import { Button } from '../../components/ui/basics';
import { Segments } from '../../components/ui/inputs';
import { useItemMenu } from '../../components/ui/itemMenu';
import { Dialog } from '../../components/ui/overlays';
import { BlockList } from '../../shell/BlockMenu';
import { UPDATE_FIRST, useOlder } from '../../shell/Notices';
import { changeTexts, type ChangeTexts } from './changes';
import { CompareRunsMenu } from './CompareRunsMenu';
import { LiveView, useReports } from './Live';
import { warnedText, warningsOf, type FitResult, type FitWarning } from './result';
import { ResultView } from './Results';
import { stoppedText } from './time';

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
          const result = JSON.parse(text) as FitResult & { fitter?: { type?: string } };
          const best = result.solutions[0];
          return { chi2: best?.reduced_chi2 ?? null, bic: best?.bic ?? null, ndata: best?.nresiduals ?? null, warnings: warningsOf(result), fitter: result.fitter?.type ?? null };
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
    // (of a run, the last that made it or resumed it)
    const jobOf = (run: string) => jobs.findLast((job) => (job.task === 'fit' && job.run === run) || (job.task === 'resume' && job.options.output_dir === run)) ?? null;
    // (in the order of their numbers, as the server lists them)
    const entries: RunEntry[] = runs
      .filter((run) => run.setup === name)
      .map((run) => ({ key: run.path, title: `#${run.number}`, setup: name, number: run.number, run: run.path, job: jobOf(run.path) }));
    for (const job of mine) {
      if (job.run !== null && entries.some((entry) => entry.run === job.run)) continue;
      if (job.state !== 'queued' && job.state !== 'running') continue;
      entries.push({ key: job.id, title: 'Waiting', setup: name, number: null, run: job.run, job });
    }
    return entries;
  }, [runs, jobs, name, path]);
}

// The texts of what changed in the recipe of a run, or of a setup (their
// paths), since a run (see useRecipeChanges); null until known
export function useChangeTexts(path: string | null, since: string | null, version?: string): ChangeTexts | null {
  const changes = useRecipeChanges(path, since, version).data;
  const schema = useSchema().data;
  return useMemo(() => (changes && schema ? changeTexts(changes, schema) : null), [changes, schema]);
}

// The state of a run, as a word and a sign (never colour alone): of its
// job while it waits or runs, or if it failed before its end, which its
// manifest cannot say if it was killed; else of its manifest; of one that
// is done with something wrong, what (warning: all of it, in lines)
export function runState(entry: RunEntry, status: string | undefined, result: FitResultGlance | null): { word: string; sign: string; state: string; warning: string | null } {
  const ofJob = entry.job?.state;
  const state = ofJob === 'queued' || ofJob === 'running' || (ofJob === 'failed' && status !== 'complete') ? ofJob : (status ?? ofJob ?? 'unknown');
  const signs: Record<string, [string, string]> = {
    queued: ['Waiting', '◌'],
    running: ['Running', '●'],
    complete: ['Done', '✓'],
    stopped: ['Stopped', '■'],
    interrupted: ['Stopped', '■'],
    failed: ['Failed', '✕'],
    cancelled: ['Cancelled', '✕'],
  };
  const [word, sign] = signs[state] ?? [state, '·'];
  const warnings = state === 'complete' ? (result?.warnings ?? []) : [];
  const warned = warnedText(warnings);
  return warned === null ? { word, sign, state, warning: null } : { word: upperFirst(warned), sign: '!', state: 'warned', warning: warnings.map(({ message }) => message).join('\n') };
}

// The sign of the state of a run, in its colour, with what it says on hover
export function RunSign({ word, sign, state, warning }: ReturnType<typeof runState>) {
  return (
    <span className="fx-state-sign" data-state={state} title={warning ?? word}>
      {sign}
    </span>
  );
}

// What resumes a run that stopped before its end, or failed (null: it
// cannot, or is not one): it goes on from the log of its evaluations. That
// of a least-squares fit cannot take the place of its evaluations, so it
// resumes only its bootstrap.
export function useResume(run: string | null, state: string, products: { kind?: unknown; path?: unknown }[]): (() => void) | null {
  const submit = useSubmitJob();
  const older = useOlder();
  const of = (kind: string) => products.find((p) => p.kind === kind);
  const stopped = run !== null && !older && ['stopped', 'interrupted', 'failed'].includes(state) && of('evaluations') !== undefined;
  const config = of('config');
  const recipe = usePiece(stopped && config ? `${run}/${String(config.path)}` : null).data;
  const kinds = useFitterKinds().data;
  if (!stopped || kinds === undefined || !isObject(recipe) || !isObject(recipe.fitter)) return null;
  const { fitter } = recipe;
  // (of a fitter that runs another, that of the other)
  const types = [fitter.type, isObject(fitter.local) ? fitter.local.type : undefined];
  const residuals = kinds.some((kind) => types.includes(kind.type) && kind.needs.includes('residuals'));
  if (residuals && of('bootstrap_log') === undefined) return null;
  return () => submit.mutate({ task: 'resume', options: { output_dir: run }, preview: false });
}

// The card of a run in the strip (since: the folder of the run before it,
// if there is one), with its menu: Stop while it runs, else Resume, of one
// that can, and Delete
export function RunCard({ entry, since, current, onOpen, onDelete }: { entry: RunEntry; since: string | null; current: boolean; onOpen: () => void; onDelete: () => void }) {
  const manifest = useRun(entry.run).data;
  const result = useResultGlance(entry.run);
  const shown = runState(entry, manifest?.status, result);
  const { word, state } = shown;
  const changes = useChangeTexts(entry.run, since);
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
  const stop = useStopJob();
  const resume = useResume(entry.run, state, manifest?.products ?? []);
  const older = useOlder();
  const button = useRef<HTMLButtonElement>(null);
  const { job } = entry;
  const running = state === 'running' || state === 'queued';
  const { menu, onContextMenu } = useItemMenu({
    label: `The run ${entry.title}`,
    title: running ? 'Stop the run' : 'Delete the run',
    entries:
      running && job
        ? [{ label: 'Stop', onClick: () => stop.mutate(job.id) }]
        : [
            ...(resume ? [{ label: 'Resume', onClick: resume }] : []),
            // (one that runs with no job was started elsewhere, e.g. in a terminal)
            { label: 'Delete…', onClick: onDelete, disabled: running || older, description: running ? 'it runs, started elsewhere' : older ? UPDATE_FIRST : undefined },
          ],
    item: button,
  });
  return (
    <li className="fx-run-card" onContextMenu={onContextMenu}>
      <button ref={button} aria-current={current || undefined} onClick={onOpen}>
        <span className="fx-strip-top">
          <RunSign {...shown} />
          <span className="fx-strip-title">{entry.title}</span>
          <span className="fx-strip-time" title={created ? when(created) : undefined}>
            {created && whenBriefly(created)}
          </span>
        </span>
        <span className="fx-strip-glance">{glance}</span>
        {shown.warning !== null && (
          <span className="fx-strip-glance fx-strip-warned" title={shown.warning}>
            {word.toLowerCase()}
          </span>
        )}
        <span className="fx-strip-glance" title={changes?.all.join('\n')}>
          {since === null ? 'the first run' : changes && changesText(changes, 1)}
        </span>
      </button>
      <div className="fx-strip-menu">{menu}</div>
    </li>
  );
}

// What changed, in one line: the first few changes, and how many more
function changesText({ short }: ChangeTexts, most: number): string {
  if (short.length === 0) return 'the same recipe';
  const more = short.length - most;
  return more > 0 ? `${short.slice(0, most).join(' · ')} · ${more} more` : short.join(' · ');
}

// What deletes a run, once it is confirmed: the comparisons that compare
// it lose it
export function DeleteRunDialog({ project, entry, onClose, onDeleted }: { project: string; entry: RunEntry & { run: string }; onClose: () => void; onDeleted: () => void }) {
  const remove = useDeleteRun(project);
  const comparing = useComparing(project, [entry.run]);
  return (
    <Dialog title="Delete the run" onClose={onClose}>
      <div className="dialog-form">
        <p>
          This deletes the run <b className="mono">{entry.title}</b> of the fit <b className="mono">{entry.setup}</b>, with its result and all its files (
          <span className="mono">{entry.run}</span>).
        </p>
        {comparing.length > 0 && <BlockList blocks={comparing}>It also leaves:</BlockList>}
        {remove.error && <p className="error">{remove.error.message}</p>}
        <div className="dialog-actions">
          <Button onClick={onClose}>Cancel</Button>
          <Button kind="danger" disabled={remove.isPending} onClick={() => remove.mutate(entry.run, { onSuccess: onDeleted })}>
            Delete
          </Button>
        </div>
      </div>
    </Dialog>
  );
}

// A run: its state and times, what changed in its recipe since the run
// before it (null: it is the first), Stop while it runs, Resume of one
// that stopped, and its result (see Results), its log, or its recipe as it
// ran
export function RunPage({ project, entry, before, onStarts }: { project: string; entry: RunEntry; before: RunEntry | null; onStarts: (values: Record<string, number>) => void }) {
  const manifest = useRun(entry.run).data;
  const stop = useStopJob();
  const { word, state } = runState(entry, manifest?.status, useResultGlance(entry.run));
  const changes = useChangeTexts(entry.run, before?.run ?? null);
  const running = state === 'running' || state === 'queued';
  const products = manifest?.products ?? [];
  const resume = useResume(entry.run, state, products);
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
  // (where one that stopped was, as its reports say)
  const stopped = state === 'stopped' || state === 'interrupted';
  const reports = useReports(stopped ? productPath('progress') : null, false, manifest?.updated ?? '');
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
          {before && changes && (
            <span className="fx-run-changes" title={changes.all.join('\n')}>
              Since {before.title}: {changesText(changes, 3)}
            </span>
          )}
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
          {resume && (
            <Button kind="small" title="Goes on from where it stopped" onClick={resume}>
              Resume
            </Button>
          )}
          {entry.run && !running && productPath('fit_result') !== null && <CompareRunsMenu project={project} run={entry.run} setup={entry.setup} />}
          {entry.run && <span className="fx-faint fx-small fx-run-folder">{entry.run}</span>}
        </span>
      </div>
      <div className="fx-scroll">
        {entry.job?.state === 'failed' && entry.job.output && <pre className="fx-log fx-log-error">{entry.job.output}</pre>}
        {state === 'queued' ? (
          <p className="ob-text">It waits for a free place on the server; it runs as the runs before it end.</p>
        ) : tab === 'result' ? (
          running ? <LiveView path={productPath('progress')} version={manifest?.updated ?? ''} /> : entry.run && entry.number !== null && <ResultView run={entry.run} name={runFileName(entry.setup, entry.number)} products={products as { kind: string; path: string; ids?: Record<string, string> }[]} stopped={stopped ? stoppedText(reports) : null} onStarts={onStarts} />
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
