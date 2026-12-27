// The picture of a comparison: fit results side by side, each the best fit
// of a run, in a colour of its own. Its tabs: the board (see Board: a
// dataset, then of each result that fitted it its model and its residuals,
// as the run's best fit, see fittedConfig, is evaluated as the fit
// evaluates it; of results of several datasets, one at a time, a tab
// each); the merits (by dataset, of the results that fitted it: the χ²
// reduced on it, and of the fit as a whole its χ², free parameters, AIC,
// BIC, how far its BIC is behind the best, its evidence, evaluations, time
// and whether it converged: those of a joint fit are of more data, so they
// are not compared); the values (the parameters of every result side by
// side with their errors, see comparedValues, boxed where a result differs
// from the best, or from the first of results of several datasets, by more
// than their errors, and marked where one ended at a limit of its range);
// and the curves (the rotation, dispersion and light of each result's
// first galaxy, with their bands of its posterior, see the server's
// /views/run-curves).
import { useState } from 'react';
import { useRunProductTexts, useRunCurves, useRuns, useSetupsObserved } from '../../api/queries';
import { duration, grouped, significant } from '../../components/format';
import { CsvButton } from '../../components/CsvButton';
import { CurvePlot, type Curve } from '../../components/CurvePlot';
import { BoardBody, BoardTools, itemArrays, useBoardDisplay, type CubeView } from '../fit/Board';
import { NO_MARKS, type BoardModel, type Marks } from '../fit/BoardParts';
import { fittedConfig, withBands, type RunCurves } from '../fit/Results';
import { errorsText, evidenceText, warnedText, warningsOf, type Estimate, type FitResult } from '../fit/result';
import { comparedTable, curvesTable } from '../fit/resultTables';
import { comparedValues, useParamFacts, valuesOf, type ComparedValue } from '../fit/resultValues';
import { unitText } from '../../components/units';

export interface CompareResult {
  // The run (its folder, relative to the workspace), its title, its name in
  // files, its colour (of CSS), the datasets that it fitted, each at its
  // observation, and whether it is left off the board and the curves
  run: string;
  title: string;
  name: string;
  colour: string;
  datasets: { observation: number; name: string }[];
  hidden: boolean;
}

type Tab = 'board' | 'merits' | 'values' | 'curves';

const TABS: { value: Tab; label: string }[] = [
  { value: 'board', label: 'Board' },
  { value: 'merits', label: 'Merits' },
  { value: 'values', label: 'Values' },
  { value: 'curves', label: 'Curves' },
];

// What is known of a result: its result (fit/result.json), its best fit
// (see fittedConfig), and its evaluation there (and why not), through its
// observation of the dataset on the board, or of its first
interface Known {
  result: CompareResult;
  fit: FitResult | null;
  best: string | null;
  observed: ReturnType<typeof useSetupsObserved>[number];
}

// The observation of a dataset by a result (undefined: it did not fit it)
function observationOf(result: CompareResult, dataset: string): number | undefined {
  return result.datasets.find(({ name }) => name === dataset)?.observation;
}

// The χ² reduced of a result on a dataset that it fitted (null: not known)
function chi2On({ result, observed }: Known, dataset: string): number | null {
  return observed.data?.merits?.observations[observationOf(result, dataset) ?? -1]?.reduced_chi2 ?? null;
}

export function ComparePicture({ project, name, datasets, results }: { project: string; name: string; datasets: string[]; results: CompareResult[] }) {
  const [tab, setTab] = useState<Tab>('board');
  // (the dataset on the board: the first, until one is chosen)
  const [chosen, setChosen] = useState<string | null>(null);
  const dataset = chosen !== null && datasets.includes(chosen) ? chosen : datasets[0];
  const runs = results.map((result) => result.run);
  const manifests = useRuns(runs);
  const best = manifests.map((manifest, i) => {
    const product = fittedConfig(manifest?.products ?? []);
    return product ? `${runs[i]}/${String(product.path)}` : null;
  });
  const fitTexts = useRunProductTexts(runs, 'fit_result');
  // (those of other datasets than that on the board, for the merits only)
  const observed = useSetupsObserved(
    results.map((result, i) => {
      const observation = observationOf(result, dataset);
      return { path: best[i] ?? '', setup: best[i] && (observation !== undefined || tab === 'merits') ? null : undefined, observation: observation ?? result.datasets[0]?.observation ?? 0 };
    }),
  );
  const known: Known[] = results.map((result, i) => ({ result, fit: parsed<FitResult>(fitTexts[i]), best: best[i], observed: observed[i] }));
  return (
    <section className="fx-cp">
      <div className="fx-cp-tabs" role="tablist" aria-label="What of the results">
        {TABS.map((each) => (
          <button key={each.value} role="tab" className="fx-cp-tab" aria-selected={tab === each.value} onClick={() => setTab(each.value)}>
            {each.label}
          </button>
        ))}
      </div>
      <div className="fx-cp-pane">
        {tab === 'board' ? (
          <CompareBoard known={known} datasets={datasets} dataset={dataset} onDataset={setChosen} name={`${projectName(project)}-${dataset}`} />
        ) : tab === 'merits' ? (
          <Merits known={known} datasets={datasets} />
        ) : tab === 'values' ? (
          <Values known={known} several={datasets.length > 1} name={name} />
        ) : (
          <Curves known={known} name={name} />
        )}
      </div>
    </section>
  );
}

// A JSON text read (none: none, or not JSON)
function parsed<T>(text: string | undefined): T | null {
  if (!text) return null;
  try {
    return JSON.parse(text) as T;
  } catch {
    return null;
  }
}

// (the name of a project, of its path)
function projectName(project: string): string {
  return project.split('/').pop() ?? project;
}

// The best of the results that fitted one dataset, the same, alone (the
// least BIC), whose merits are comparable; none if none has one
function bestOf(known: Known[]): Known | null {
  const comparable = known.filter((k) => k.result.datasets.length === 1 && k.fit?.solutions[0]?.bic != null);
  return comparable.reduce<Known | null>((best, k) => (best === null || k.fit!.solutions[0].bic! < best.fit!.solutions[0].bic! ? k : best), null);
}

// ---------------------------------------------------------------------------
// The board

// The results that fitted a dataset, against it; of several datasets, a tab
// each
function CompareBoard({ known: every, datasets, dataset, onDataset, name }: { known: Known[]; datasets: string[]; dataset: string; onDataset: (dataset: string) => void; name: string }) {
  const display = useBoardDisplay();
  // (the view and the marks of each dataset, kept as it changes)
  const [views, setViews] = useState<Record<string, CubeView>>({});
  const [marks, setMarks] = useState<Record<string, Marks>>({});
  const view = views[dataset] ?? 'channels';
  const known = every.filter((k) => observationOf(k.result, dataset) !== undefined);
  const shown = known.filter((k) => !k.result.hidden);
  const ready = shown.filter((k) => k.observed.data && k.observed.data.observation === observationOf(k.result, dataset));
  // (all on the grid of the first: the same dataset)
  const shape = ready[0]?.observed.data?.arrays.find((array) => array.kind === 'model')?.shape.join();
  const models: BoardModel[] = ready
    .filter((k) => k.observed.data!.arrays.find((array) => array.kind === 'model')?.shape.join() === shape)
    .map((k) => ({ key: k.result.run, name: k.result.title, colour: k.result.colour, chi2: chi2On(k, dataset), observed: k.observed.data!, items: itemArrays(k.observed.data!) }));
  // (why a result is not on the board: its evaluation failed, or its run,
  // its result read, has no best fit)
  const failed = shown
    .map((k) => [k, k.observed.error?.message ?? (k.best === null && k.fit !== null ? 'its run has no best fit' : null)] as const)
    .filter(([, why]) => why !== null);
  const waiting = shown.filter((k) => !k.observed.data && !k.observed.error && k.best !== null);
  const off = ready.filter((k) => !models.some((m) => m.key === k.result.run));
  return (
    <div className="fx-cp-board">
      <div className="fx-cp-board-head">
        {datasets.length > 1 && (
          <div className="fx-cp-datasets" role="tablist" aria-label="The dataset on the board">
            {datasets.map((each) => (
              <button key={each} role="tab" className="fx-bd-tab" aria-selected={each === dataset} title="The results that fitted it, against it" onClick={() => onDataset(each)}>
                {each}
              </button>
            ))}
          </div>
        )}
        <span className="fx-faint fx-small">
          {shown.length === 0 ? 'Every result is hidden.' : `${models.length} of ${known.length} results on the board${known.length > shown.length ? `, ${known.length - shown.length} hidden` : ''}`}
          {waiting.length > 0 && ` · evaluating ${waiting.map((k) => k.result.title).join(', ')}…`}
        </span>
        <BoardTools display={display} models={models} name={name} view={view} />
      </div>
      {failed.map(([k, why]) => (
        <p key={k.result.run} className="fx-bd-error">
          {k.result.title}: {why}
        </p>
      ))}
      {off.map((k) => (
        <p key={k.result.run} className="fx-bd-error">
          {k.result.title}: not on the grid of the dataset of the others
        </p>
      ))}
      {models.length > 0 ? (
        <BoardBody
          models={models}
          data="Dataset"
          display={display}
          view={view}
          onView={(next) => setViews({ ...views, [dataset]: next })}
          marks={marks[dataset] ?? NO_MARKS}
          onMarks={(change) => setMarks((each) => ({ ...each, [dataset]: change(each[dataset] ?? NO_MARKS) }))}
        />
      ) : (
        shown.length > 0 && (
          <div className="fx-bd-wait">
            <div className="gx-map-wait" />
          </div>
        )
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// The merits

function Merits({ known, datasets }: { known: Known[]; datasets: string[] }) {
  return (
    <div className="fx-card">
      <div className="fx-card-head">
        <h2>Merits</h2>
        <span className="fx-faint fx-small">{datasets.length > 1 ? 'by dataset: BICs of different data do not compare' : 'of the same dataset: comparable'}</span>
      </div>
      <div className="fx-cp-table">
        <table className="fx-cp-merits">
          <thead>
            <tr>
              <th>Result</th>
              <th className="fx-num fx-cp-math">χ²ᵣ</th>
              <th className="fx-num fx-cp-math">χ²</th>
              <th className="fx-num">Free</th>
              <th className="fx-num">AIC</th>
              <th className="fx-num">BIC</th>
              <th className="fx-num fx-cp-math">ΔBIC</th>
              <th className="fx-num fx-cp-math">ln Z</th>
              <th className="fx-num">Evaluations</th>
              <th className="fx-num">Time</th>
              <th>Ended</th>
            </tr>
          </thead>
          {datasets.map((dataset) => (
            <tbody key={dataset}>
              {datasets.length > 1 && (
                <tr>
                  <th colSpan={11} scope="rowgroup" className="fx-cp-dataset">
                    {dataset}
                  </th>
                </tr>
              )}
              <MeritRows known={known.filter((k) => observationOf(k.result, dataset) !== undefined)} dataset={dataset} />
            </tbody>
          ))}
        </table>
      </div>
      <p className="fx-cp-note">ΔBIC is against the best of the results that fitted the same dataset alone; ln Z is of nested samplers, and depends on the ranges and priors of the parameters. χ²ᵣ is of one dataset alone, for every result.</p>
    </div>
  );
}

// The merits of the results that fitted a dataset, a line each
function MeritRows({ known, dataset }: { known: Known[]; dataset: string }) {
  const best = bestOf(known);
  const bestBic = best?.fit?.solutions[0]?.bic ?? null;
  return known.map((k) => {
    const solution = k.fit?.solutions[0];
    const evidence = k.fit?.evidence;
    const warnings = k.fit ? warningsOf(k.fit) : [];
    const chi2 = chi2On(k, dataset);
    const others = k.result.datasets.filter(({ name }) => name !== dataset);
    return (
      <tr key={k.result.run} data-hidden={k.result.hidden || undefined}>
        <td>
          <ResultName result={k.result} />
          {k === best && known.length > 1 && <span className="fx-cp-best">BEST</span>}
        </td>
        <td className="fx-num">{chi2 !== null ? significant(chi2, 4) : k.observed.isPending && k.best ? '…' : '—'}</td>
        {others.length > 0 ? (
          <td className="fx-num fx-faint fx-cp-joint" colSpan={5}>
            also fitted {others.map(({ name }) => name).join(', ')}: its χ², AIC and BIC are of all of them, so they are not compared here
          </td>
        ) : (
          <>
            <td className="fx-num">{number(solution?.chi2)}</td>
            <td className="fx-num">{solution ? Object.keys(solution.free).length : '—'}</td>
            <td className="fx-num">{number(solution?.aic)}</td>
            <td className="fx-num">{number(solution?.bic)}</td>
            <td className="fx-num">{solution?.bic != null && bestBic !== null ? (k === best ? '0' : `+${grouped(solution.bic - bestBic)}`) : '—'}</td>
          </>
        )}
        <td className="fx-num">{evidence ? evidenceText(evidence) : <span className="fx-faint">—</span>}</td>
        <td className="fx-num">{k.fit ? grouped(k.fit.nevals) : '—'}</td>
        <td className="fx-num">{k.fit ? duration(k.fit.time) : '—'}</td>
        <td title={warnings.map(({ message }) => message).join('\n') || undefined}>{k.fit ? warnings.length === 0 ? 'converged' : <span className="fx-cp-flag">▲ {warnedText(warnings)}</span> : '—'}</td>
      </tr>
    );
  });
}

// A number of the merits, whole, its thousands apart (none: —)
function number(value: number | null | undefined): string {
  return value === null || value === undefined || !Number.isFinite(value) ? '—' : grouped(value);
}

// The name of a result, with the mark of its colour
function ResultName({ result }: { result: CompareResult }) {
  return (
    <span className="fx-cp-name">
      <i style={{ background: result.colour }} />
      {result.title}
    </span>
  );
}

// ---------------------------------------------------------------------------
// The values

// Whether two estimates differ by more than their errors, those towards
// each other (without errors: not known, so no)
function apart(a: Estimate, b: Estimate): boolean {
  const [lower, upper] = a.value < b.value ? [a, b] : [b, a];
  return lower.above !== null && upper.below !== null && upper.value - lower.value > Math.hypot(lower.above, upper.below);
}

function Values({ known, several, name }: { known: Known[]; several: boolean; name: string }) {
  const facts = useParamFacts(known.map((k) => k.best));
  const rows = comparedValues(known.map((k, i) => (k.fit ? valuesOf(k.fit, facts[i]) : [])));
  // (what the others are compared with: the best of one dataset, else the
  // first that has values)
  const reference = (several ? null : bestOf(known)) ?? known.find((k) => k.fit?.solutions[0]) ?? null;
  return (
    <div className="fx-card">
      <div className="fx-card-head">
        <h2>Values</h2>
        <span className="fx-faint fx-small">the best fit ± its error (of samplers, the median and the range of 68% of the samples); a box where a result differs from {reference ? reference.result.title : 'the best'} by more than their errors</span>
        <span className="fx-right">
          <CsvButton
            name={`${name}-values`}
            table={() =>
              comparedTable(
                rows,
                known.map((k) => k.result.name),
              )
            }
          />
        </span>
      </div>
      <div className="fx-cp-table">
        <table className="fx-cp-values">
          <thead>
            <tr>
              <th>Parameter</th>
              {known.map((k) => (
                <th key={k.result.run} className="fx-num" data-hidden={k.result.hidden || undefined}>
                  <ResultName result={k.result} />
                  {several && <small>{k.result.datasets.map(({ name }) => name).join(' + ')}</small>}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.key}>
                <td>
                  {row.title ?? row.name}
                  {row.radius !== null && ` at ${significant(row.radius, 4)}″`} <small className="fx-faint">{row.title === null ? '' : row.name}</small>
                  {row.unit && <small className="fx-faint"> {unitText(row.unit)}</small>}
                </td>
                {known.map((k, i) => (
                  <td key={k.result.run} className="fx-num" data-hidden={k.result.hidden || undefined}>
                    <ValueCell row={row} index={i} known={known} reference={reference} />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="fx-cp-note">
        The parameters of every result; — where a model has no such parameter. Fixed values are greyed, without errors.
        {several && ' The centre counts from the reference position of each dataset.'}
      </p>
    </div>
  );
}

// The value of a result in a row of the values, with its errors: marked if
// it ended at a limit of its range, boxed if it differs from that of the
// reference
function ValueCell({ row, index, known, reference }: { row: ComparedValue; index: number; known: Known[]; reference: Known | null }) {
  const value = row.values[index];
  if (value === null) return <span className="fx-faint">—</span>;
  if (value.state !== 'free') return <span className="fx-faint">{significant(value.value, 4)}</span>;
  const theirs = reference === null ? null : row.values[known.indexOf(reference)];
  const differs = theirs !== null && theirs !== value && theirs.state === 'free' && apart(value, theirs);
  return (
    <>
      {value.limit && <small className="fx-cp-flag">at its {value.limit} </small>}
      <span className={differs ? 'fx-cp-differs' : undefined} title={differs ? `differs from ${reference!.result.title} by more than their errors` : undefined}>
        {significant(value.value, 4)}
        <small>{errorsText(value)}</small>
      </span>
    </>
  );
}

// ---------------------------------------------------------------------------
// The curves

// The curves of each family drawn, by the prefix of the names of the
// functions of the components (see the server's _curves), its title, its
// unit and whether on a logarithmic axis
const FAMILIES = [
  { prefix: 'rotation', title: 'Rotation', unit: 'km/s', log: false },
  { prefix: 'dispersion', title: 'Dispersion', unit: 'km/s', log: false },
  { prefix: 'density', title: 'Light', unit: '', log: true },
] as const;

function Curves({ known, name }: { known: Known[]; name: string }) {
  const shown = known.filter((k) => !k.result.hidden);
  const curves = useRunCurves(shown.map((k) => k.result.run));
  const failed = shown.map((k, i) => [k, curves[i].error] as const).filter(([, error]) => error);
  const infos = shown.map((k, i) => [k, curves[i].data] as const).filter((pair): pair is readonly [Known, RunCurves] => pair[1] !== undefined);
  // (the radii of the plot: of the curves reaching farthest)
  const radius = infos.reduce<(number | null)[]>((most, [, info]) => ((info.curves.radius?.length ?? 0) && (info.curves.radius![info.curves.radius!.length - 1] ?? 0) > (most[most.length - 1] ?? 0) ? info.curves.radius! : most), []);
  return (
    <div className="fx-cp-curves">
      {failed.map(([k, error]) => (
        <p key={k.result.run} className="fx-bd-error">
          {k.result.title}: {error!.message}
        </p>
      ))}
      {shown.length === 0 && <p className="fx-cp-empty">Every result is hidden.</p>}
      {shown.length > 0 && infos.length === 0 && failed.length === 0 && <div className="gx-map-wait fx-cp-wait" />}
      {FAMILIES.map((family) => {
        const drawn: Curve[] = infos.flatMap(([k, info]) => familyCurves(info, family.prefix, k.result, infos.length > 1));
        if (drawn.length === 0) return null;
        const banded = infos.some(([, info]) => info.nsamples > 0);
        return (
          <div key={family.prefix} className="fx-card">
            <div className="fx-card-head">
              <h2>{family.title}</h2>
              <span className="fx-faint fx-small">each result's first galaxy at its best fit{banded ? ', ±1σ of the samples of its posterior, if it has one' : ''}</span>
              <span className="fx-right">
                <CsvButton name={`${name}-${family.title.toLowerCase()}`} table={() => curvesTable(drawn, radius, family.unit)} />
              </span>
            </div>
            <div className="fx-curves">
              <CurvePlot curves={drawn} radius={radius} unit={family.unit} log={family.log} empty="No curves." />
            </div>
          </div>
        );
      })}
    </div>
  );
}

// The curves of a family of the components of a result's first galaxy (of
// each component, e.g. rotation_disk), in its colour, with their bands,
// named after the result as files name it (e.g. 'fit-run1 rotation_disk')
function familyCurves(info: RunCurves, prefix: string, result: CompareResult, named: boolean): Curve[] {
  const names = Object.keys(info.curves).filter((name) => (name === prefix || name.startsWith(`${prefix}_`)) && !name.includes(':'));
  const curves = names.map(
    (name): Curve => ({
      name,
      label: [named ? result.title : null, names.length > 1 || !named ? name.slice(prefix.length + 1) || prefix : null].filter(Boolean).join(' · '),
      colour: result.colour,
      values: info.curves[name],
      radius: info.curves.radius,
      width: 2,
    }),
  );
  return withBands(curves, info).map((curve) => ({ ...curve, name: `${result.name} ${curve.name}` }));
}
