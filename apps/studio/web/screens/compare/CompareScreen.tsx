// The screen of a comparison (comparisons/<name>, see comparison.ts): the
// results of fits side by side. Its sheet: the datasets that its results
// fitted (a picture of each, what it is and how many are of it; it
// opens), and the results, each the best fit of a run, in a colour of its
// own (that of its rows on the board and of its curves): its fit and
// number, what is wrong with it, if anything, the data it fitted (if not
// all fitted the same), its fitter and when it ran, its χ² reduced and how far its BIC is behind the best of
// those that fitted the same dataset alone (BICs of other data, e.g. of a
// joint fit, do not compare), what hides it from the picture, and its menu
// (its fit, or out of the comparison); what adds one, from the runs of the
// project, by fit (those still running, or that failed, not yet). Its
// picture: the results against their data (see ComparePicture). Its edits
// are written to its file when saved (also Ctrl+S).
import { useState } from 'react';
import { useFittedRuns, useSchema } from '../../api/queries';
import { joinPath } from '../../components/FilePicker';
import { grouped, significant, when } from '../../components/format';
import { titleOf, type Defs } from '../../components/schema';
import { DropMenu, type MenuEntry } from '../../components/ui/overlays';
import { PieceHead } from '../../components/ui/pieces';
import { SheetLayout } from '../../components/ui/sheet';
import { useBlockHead } from '../../shell/BlockMenu';
import { SaveControls, ScreenHead } from '../../shell/ScreenHead';
import { useStudio } from '../../studio';
import { useEditedBlock } from '../editing';
import { DatasetKind, DatasetPicture } from '../fit/pictures';
import { useResultGlances, type FitResultGlance } from '../fit/Runs';
import { ComparePicture, type CompareResult } from './ComparePicture';
import { Warned } from './Warned';
import { comparedRuns, comparisonOf, datasetNames, datasetsOf, onlyDataset, resultColour, runFileName, runInProject, runTitle, type FittedRun } from '../../components/comparison';

// A result of the comparison: its run, relative to the project, in its
// colour (fitted null: the project has no such run)
interface Result {
  run: string;
  colour: string;
  fitted: FittedRun | null;
}

export function CompareScreen({ name }: { name: string }) {
  const { project } = useStudio();
  const root = project ?? '.';
  const edited = useEditedBlock(root, 'comparisons', name);
  const head = useBlockHead(root, 'comparisons', name);
  const defs = useSchema().data?.$defs as Defs | undefined;
  const runs = comparedRuns(edited.options);
  const fitted = useFittedRuns(root).data;
  // (the results hidden from the picture, by run: of the screen, not saved)
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const results: Result[] = runs.map((run, i) => ({ run, colour: resultColour(i), fitted: fitted?.find((f) => f.run === joinPath(root, run)) ?? null }));
  const found = results.flatMap((r) => (r.fitted ? [r.fitted] : []));
  const datasets = datasetNames(found);
  const shown: CompareResult[] = results.flatMap(({ run, colour, fitted: f }) => (f ? [{ run: f.run, title: runTitle(f.setup, f.number), name: runFileName(f.setup, f.number), colour, datasets: datasetsOf(f), hidden: hidden.has(run) }] : []));
  if (project === null) return null;
  return (
    <section className="screen cp-screen">
      <ScreenHead up="compare" tags={[...(datasets.length ? [datasets.length === 1 ? datasets[0] : `${datasets.length} datasets`] : []), `${runs.length} ${runs.length === 1 ? 'result' : 'results'}`]} title={head.title}>
        <SaveControls saving={edited} />
        {head.menu}
      </ScreenHead>
      {edited.error && <p className="error screen-error">{edited.error.message}</p>}
      {!edited.options || !fitted ? (
        <p className="note screen-error">Reading the comparison…</p>
      ) : (
        <SheetLayout
          className="cp-body"
          width={400}
          sheet={
            <aside className="lp-sheet ob-sheet cp-sheet" aria-label="The comparison">
              {datasets.length > 0 && <DatasetsGroup project={project} datasets={datasets} pieces={edited.blocks.datasets ?? []} runs={found} defs={defs} />}
              <ResultsGroup
                results={results}
                several={datasets.length > 1}
                fitted={fitted}
                hidden={hidden}
                defs={defs}
                onHide={(run) => setHidden((h) => (h.has(run) ? new Set([...h].filter((r) => r !== run)) : new Set([...h, run])))}
                onChange={(next) => edited.set(comparisonOf(next))}
              />
            </aside>
          }
          picture={shown.length ? <ComparePicture project={project} name={name} datasets={datasets} results={shown} /> : <p className="cp-empty">Add a result: the best fit of a run, of any dataset.</p>}
        />
      )}
    </section>
  );
}

// The datasets that the results fitted: a picture of each, what it is and
// how many fitted it; each that is a piece of the project opens
function DatasetsGroup({ project, datasets, pieces, runs, defs }: { project: string; datasets: string[]; pieces: string[]; runs: FittedRun[]; defs: Defs | undefined }) {
  const { go } = useStudio();
  return (
    <div className="fx-group" data-kind="dataset">
      <section className="sh-block">
        <h3 className="fx-group-head">
          <i className="fx-mark" data-kind="dataset" aria-hidden="true" />
          {datasets.length === 1 ? 'Dataset' : 'Datasets'} <span className="sh-say">what the results fitted</span>
        </h3>
        {datasets.map((name) => {
          const piece = pieces.includes(name);
          const of = runs.filter((run) => datasetNames([run]).includes(name)).length;
          return (
            <div key={name} className="fx-pictured">
              <DatasetPicture project={project} dataset={piece ? name : null} label={name} />
              <div className="sh-piece fx-piece">
                <PieceHead
                  kind="dataset"
                  name={name}
                  type={<DatasetKind project={project} dataset={piece ? name : null} defs={defs} />}
                  summary={of === runs.length ? 'every result below fitted it' : `${of} of the ${runs.length} results below`}
                  open={false}
                  foldable={false}
                  selected={false}
                  onFold={() => {}}
                  onSelect={() => piece && go({ kind: 'block', folder: 'datasets', name })}
                />
              </div>
            </div>
          );
        })}
      </section>
    </div>
  );
}

// The results of the comparison, each in its colour (see the head of the
// module), and what adds one
function ResultsGroup({
  results,
  several,
  fitted,
  hidden,
  defs,
  onHide,
  onChange,
}: {
  results: Result[];
  // Whether they are of several datasets
  several: boolean;
  // The runs of the project, which can be added
  fitted: FittedRun[];
  hidden: Set<string>;
  defs: Defs | undefined;
  onHide: (run: string) => void;
  onChange: (runs: string[]) => void;
}) {
  const { project } = useStudio();
  const runs = results.map((r) => r.run);
  const glances = useResultGlances(results.map((r) => r.fitted?.run ?? ''));
  // (the BICs that compare with that of each: of the results that fitted
  // the same dataset alone)
  const peers = (run: FittedRun) => {
    const dataset = onlyDataset(run);
    return dataset === null ? [] : results.flatMap(({ fitted: other }, i) => (other && onlyDataset(other) === dataset ? [glances[i]?.bic ?? null] : [])).filter((bic) => bic !== null);
  };
  // (the runs that can be added, by fit: those with a result, the others greyed)
  const left = fitted.filter((run) => !runs.includes(runInProject(project ?? '.', run.run)));
  const setups = [...new Set(left.map((run) => run.setup))];
  const adds = setups.flatMap((setup): MenuEntry[] =>
    left
      .filter((run) => run.setup === setup)
      .map((run) => ({
        label: runTitle(setup, run.number),
        description: [datasetNames([run]).join(' + '), run.status === 'complete' ? when(run.created) : run.has_result ? `${when(run.created)}, stopped before its end` : run.status].filter(Boolean).join(' · '),
        disabled: !run.has_result,
        onClick: () => onChange([...runs, runInProject(project ?? '.', run.run)]),
      })),
  );
  return (
    <div className="fx-group cp-results">
      <section className="sh-block">
        <h3 className="fx-group-head">
          Results <span className="sh-say">the best fits of runs{results.length ? ` · ${results.length}` : ''}</span>
        </h3>
        {results.length > 0 && (
          <div className="cp-list">
            {results.map((result, i) => (
              <ResultLine
                key={result.run}
                result={result}
                several={several}
                glance={glances[i]}
                peers={result.fitted ? peers(result.fitted) : []}
                hidden={hidden.has(result.run)}
                defs={defs}
                onHide={() => onHide(result.run)}
                onRemove={() => onChange(runs.filter((run) => run !== result.run))}
              />
            ))}
          </div>
        )}
        <DropMenu
          label="Add a result"
          entries={adds.length ? adds : [{ label: fitted.length ? 'Every run of the project is in it' : 'No fit has run yet', onClick: () => {}, disabled: true }]}
          target={
            <button type="button" className="ob-add" title="The best fit of a run, of any dataset">
              + Add a result
            </button>
          }
        />
      </section>
    </div>
  );
}

// A result of the list (peers: the BICs of the results that fitted the
// same dataset alone, its own among them; none of a joint fit)
function ResultLine({
  result,
  several,
  glance,
  peers,
  hidden,
  defs,
  onHide,
  onRemove,
}: {
  result: Result;
  several: boolean;
  glance: FitResultGlance | null;
  peers: number[];
  hidden: boolean;
  defs: Defs | undefined;
  onHide: () => void;
  onRemove: () => void;
}) {
  const { go } = useStudio();
  const run = result.fitted;
  const title = run ? runTitle(run.setup, run.number) : result.run;
  const best = Math.min(...peers);
  const behind = glance?.bic == null || peers.length < 2 ? null : glance.bic - best;
  const joint = run !== null && run.datasets.length > 1;
  const about = run === null ? 'the project has no such run' : [run.datasets.length === 0 ? 'its data are not known' : several ? datasetNames([run]).join(' + ') : null, glance?.fitter ? titleOf(defs, 'fitter', glance.fitter) : null, when(run.created)].filter(Boolean).join(' · ');
  return (
    <div className="cp-result" data-hidden={hidden || undefined}>
      <i className="cp-dot" style={{ background: result.colour }} aria-hidden="true" />
      <div className="cp-what">
        <b>{title}</b>
        <small title={about}>
          {glance && glance.warnings.length > 0 && (
            <>
              <Warned warnings={glance.warnings} /> ·{' '}
            </>
          )}
          {about}
        </small>
      </div>
      <span className="cp-merit">
        {glance?.chi2 != null ? significant(glance.chi2, 4) : '—'}
        <small title={joint ? 'Of all the data that it fitted' : behind === null ? undefined : `Of the results that fitted ${onlyDataset(run!)} alone`}>{joint ? 'χ²ᵣ · joint' : behind === null ? 'χ²ᵣ' : behind === 0 ? 'χ²ᵣ · best' : `ΔBIC +${grouped(behind)}`}</small>
      </span>
      <button type="button" className="cp-eye" aria-pressed={!hidden} title={hidden ? 'Show it in the picture' : 'Hide it from the picture'} onClick={onHide}>
        {hidden ? '◌' : '◉'}
      </button>
      <DropMenu
        label={`The result ${title}`}
        at="end"
        entries={[
          ...(run ? [{ label: `Open the fit ${run.setup}`, onClick: () => go({ kind: 'block', folder: 'setups', name: run.setup }) }] : []),
          { label: 'Take it out of the comparison', onClick: onRemove },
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
}
