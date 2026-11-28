// The screen of a comparison (comparisons/<name>, see comparison.ts): the
// results of fits of one dataset side by side. Its sheet: the dataset
// (what every result is compared with: a picture of it, what it is and its
// grid; another one starts the comparison anew, its results being of the
// one before), and the results, each the best fit of a run that fitted
// the dataset, in a colour of its own (that of its rows on the board and
// of its curves): its fit and number, its fitter and when it ran, its χ²
// reduced and how far its BIC is behind the best (of the runs that fitted
// that dataset alone: a joint fit's BIC is of more data, and is not
// compared), what hides it from the picture, and its menu (its fit, or
// out of the comparison); what adds one, from the runs that fitted the
// dataset, by fit (those still running, or that failed, not yet). Its
// picture: the results against the dataset (see ComparePicture). Its edits
// are written to its file when saved (also Ctrl+S).
import { useState } from 'react';
import { useFittedRuns, useSchema } from '../../api/queries';
import { joinPath } from '../../components/FilePicker';
import { significant, when } from '../../components/format';
import type { Defs } from '../../components/SchemaForm';
import { DropMenu, type MenuEntry } from '../../components/ui/overlays';
import { PieceHead } from '../../components/ui/pieces';
import { SheetLayout } from '../../components/ui/sheet';
import { useBlockHead } from '../../shell/BlockMenu';
import { SaveControls, ScreenHead } from '../../shell/ScreenHead';
import { useStudio } from '../../studio';
import { useEditedBlock } from '../editing';
import { DatasetKind, DatasetPicture } from '../fit/pictures';
import { useResultGlances, type FitResultGlance } from '../fit/Runs';
import { titleOf } from '../../components/SchemaForm';
import { ComparePicture, type CompareResult } from './ComparePicture';
import { comparisonOf, resultColour, runTitle, withComparison, type Comparison } from './comparison';

// A run that fitted the dataset, as the server says it (see /fitted)
type FittedRun = NonNullable<ReturnType<typeof useFittedRuns>['data']>[number];

export function CompareScreen({ name }: { name: string }) {
  const { project } = useStudio();
  const root = project ?? '.';
  const edited = useEditedBlock(root, 'comparisons', name);
  const head = useBlockHead(root, 'comparisons', name);
  const defs = useSchema().data?.$defs as Defs | undefined;
  const comparison = comparisonOf(edited.options);
  const fitted = useFittedRuns(root, comparison.dataset).data ?? [];
  // (the results hidden from the picture, by run: of the screen, not saved)
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const change = (next: Comparison) => edited.set(withComparison(edited.options ?? {}, next));
  // (each result: its run that fitted the dataset, if the project still
  // has it)
  const results = comparison.runs.map((run, i) => ({ run, colour: resultColour(i), fitted: fitted.find((f) => f.run === joinPath(root, run)) ?? null }));
  const glances = useResultGlances(results.map((r) => r.fitted?.run ?? ''));
  const shown: CompareResult[] = results.flatMap((r) => (r.fitted ? [{ run: r.fitted.run, title: runTitle(r.fitted.setup, r.fitted.number), colour: r.colour, observation: r.fitted.observation, hidden: hidden.has(r.run) }] : []));
  if (project === null) return null;
  return (
    <section className="screen cp-screen">
      <ScreenHead up="compare" tags={[comparison.dataset ?? 'no dataset', `${comparison.runs.length} ${comparison.runs.length === 1 ? 'result' : 'results'}`]} title={head.title}>
        <SaveControls saving={edited} />
        {head.menu}
      </ScreenHead>
      {edited.error && <p className="error screen-error">{edited.error.message}</p>}
      {!edited.options ? (
        <p className="note screen-error">Reading the comparison…</p>
      ) : (
        <SheetLayout
          className="cp-body"
          width={400}
          sheet={
            <aside className="lp-sheet ob-sheet cp-sheet" aria-label="The comparison">
              <DatasetGroup project={project} comparison={comparison} datasets={edited.blocks.datasets ?? []} defs={defs} onChange={change} />
              <ResultsGroup
                comparison={comparison}
                results={results}
                glances={glances}
                fitted={fitted}
                hidden={hidden}
                defs={defs}
                onHide={(run) => setHidden((h) => (h.has(run) ? new Set([...h].filter((r) => r !== run)) : new Set([...h, run])))}
                onChange={change}
              />
            </aside>
          }
          picture={comparison.dataset && shown.length ? <ComparePicture project={project} dataset={comparison.dataset} results={shown} /> : <p className="cp-empty">{comparison.dataset ? 'Add a result: the best fit of a run that fitted the dataset.' : 'Choose the dataset the results are compared with.'}</p>}
        />
      )}
    </section>
  );
}

// The dataset of the comparison: a picture of it, what it is and its menu
// (it opens; another one starts the comparison anew); none yet, a choice
function DatasetGroup({ project, comparison, datasets, defs, onChange }: { project: string; comparison: Comparison; datasets: string[]; defs: Defs | undefined; onChange: (next: Comparison) => void }) {
  const { go } = useStudio();
  const dataset = comparison.dataset;
  const choose = (name: string) => onChange({ dataset: name, runs: [] });
  const entries: MenuEntry[] = datasets.length ? datasets.map((n) => ({ label: n, current: n === dataset, onClick: () => n !== dataset && choose(n) })) : [{ label: 'The project has no dataset yet', onClick: () => {}, disabled: true }];
  return (
    <div className="fx-group" data-kind="dataset">
      <section className="sh-block">
        <h3 className="fx-group-head">
          <i className="fx-mark" data-kind="dataset" aria-hidden="true" />
          Dataset <span className="sh-say">what every result is compared with</span>
        </h3>
        {dataset ? (
          <div className="fx-pictured">
            <DatasetPicture project={project} dataset={dataset} label={dataset} />
            <div className="sh-piece fx-piece">
              <PieceHead
                kind="dataset"
                name={dataset}
                type={<DatasetKind project={project} dataset={dataset} defs={defs} />}
                summary="the results below fitted it"
                open={false}
                foldable={false}
                selected={false}
                onFold={() => {}}
                onSelect={() => go({ kind: 'block', folder: 'datasets', name: dataset })}
                menu={[{ label: `Open ${dataset}`, onClick: () => go({ kind: 'block', folder: 'datasets', name: dataset }) }, { label: 'Another dataset (its results go)', entries }]}
                menuTitle={`The dataset ${dataset}`}
              />
            </div>
          </div>
        ) : (
          <DropMenu label="The dataset" search={datasets.length > 8} entries={entries} target={<button type="button" className="ob-add">+ Choose the dataset</button>} />
        )}
      </section>
    </div>
  );
}

// The results of the comparison, each in its colour (see the head of the
// module), and what adds one
function ResultsGroup({
  comparison,
  results,
  glances,
  fitted,
  hidden,
  defs,
  onHide,
  onChange,
}: {
  comparison: Comparison;
  results: { run: string; colour: string; fitted: FittedRun | null }[];
  glances: (FitResultGlance | null)[];
  fitted: FittedRun[];
  hidden: Set<string>;
  defs: Defs | undefined;
  onHide: (run: string) => void;
  onChange: (next: Comparison) => void;
}) {
  const { go, project } = useStudio();
  const root = project ?? '.';
  // (the BICs that compare: of the runs that fitted the dataset alone)
  const bics = results.map((r, i) => (r.fitted?.ndatasets === 1 ? (glances[i]?.bic ?? null) : null));
  const best = Math.min(...bics.filter((b): b is number => b !== null));
  const relative = (run: FittedRun) => run.run.slice(root.length + 1);
  const taken = new Set(comparison.runs);
  // (the runs that can be added, by fit: those done, the others greyed)
  const bySetup = new Map<string, FittedRun[]>();
  for (const run of fitted) {
    if (taken.has(relative(run))) continue;
    bySetup.set(run.setup, [...(bySetup.get(run.setup) ?? []), run]);
  }
  const adds: MenuEntry[] = [...bySetup].flatMap(([setup, runs]) => [
    { section: setup } as MenuEntry,
    ...runs.map((run) => ({
      label: `#${run.number}${run.ndatasets > 1 ? ' · a joint fit' : ''}`,
      description: run.status === 'complete' ? when(run.created) : run.status,
      disabled: run.status !== 'complete',
      onClick: () => onChange({ ...comparison, runs: [...comparison.runs, relative(run)] }),
    })),
  ]);
  return (
    <div className="fx-group cp-results">
      <section className="sh-block">
        <h3 className="fx-group-head">
          Results <span className="sh-say">the best fits of runs{results.length ? ` · ${results.length}` : ''}</span>
        </h3>
        {results.length > 0 && (
          <div className="cp-list">
            {results.map((result, i) => {
              const run = result.fitted;
              const glance = glances[i];
              const bic = bics[i];
              const off = hidden.has(result.run);
              return (
                <div key={result.run} className="cp-result" data-hidden={off || undefined}>
                  <i className="cp-dot" style={{ background: result.colour }} aria-hidden="true" />
                  <div className="cp-what">
                    <b>{run ? runTitle(run.setup, run.number) : result.run}</b>
                    <small>
                      {run === null
                        ? 'the project has no such run of this dataset'
                        : [glance?.fitter ? titleOf(defs, 'fitter', glance.fitter) : null, when(run.created), run.ndatasets > 1 ? 'a joint fit: its BIC is of more data' : null].filter(Boolean).join(' · ')}
                    </small>
                  </div>
                  <span className="cp-merit">
                    {glance?.chi2 != null ? significant(glance.chi2, 4) : '—'}
                    <small>{bic === null ? (run && run.ndatasets > 1 ? 'χ²ᵣ, of all its data' : 'χ²ᵣ') : bic === best ? 'χ²ᵣ · best' : `ΔBIC +${Math.round(bic - best).toLocaleString('en-GB').replace(/,/g, ' ')}`}</small>
                  </span>
                  <button type="button" className="cp-eye" aria-pressed={!off} title={off ? 'Show it in the picture' : 'Hide it from the picture'} onClick={() => onHide(result.run)}>
                    {off ? '◌' : '◉'}
                  </button>
                  <DropMenu
                    label={`The result ${run ? runTitle(run.setup, run.number) : result.run}`}
                    at="end"
                    entries={[
                      ...(run ? [{ label: `Open the fit ${run.setup}`, onClick: () => go({ kind: 'block', folder: 'setups', name: run.setup }) }] : []),
                      { label: 'Take it out of the comparison', onClick: () => onChange({ ...comparison, runs: comparison.runs.filter((r) => r !== result.run) }) },
                    ]}
                    target={
                      <button type="button" className="sh-icon" aria-label="Its menu" title="Its menu">
                        <svg viewBox="0 0 16 16">
                          <circle cx="3.5" cy="8" r=".9" />
                          <circle cx="8" cy="8" r=".9" />
                          <circle cx="12.5" cy="8" r=".9" />
                        </svg>
                      </button>
                    }
                  />
                </div>
              );
            })}
          </div>
        )}
        {comparison.dataset && (
          <DropMenu
            label="Add a result"
            search={fitted.length > 8}
            entries={adds.length ? adds : [{ label: fitted.length ? 'Every run of this dataset is in it' : 'No run has fitted this dataset yet', onClick: () => {}, disabled: true }]}
            target={
              <button type="button" className="ob-add" title="The best fit of a run that fitted the dataset">
                + Add a result
              </button>
            }
          />
        )}
      </section>
    </div>
  );
}
