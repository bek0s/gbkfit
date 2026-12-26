// The picture of a comparison: fit results against one dataset, each the
// best fit of a run that fitted it (at the observation it fitted it with),
// in a colour of its own. Its tabs: the board (see Board: the dataset,
// then of each result shown its model and its residuals, as the run's
// best fit, see fittedConfig, is evaluated as the fit evaluates it); the
// merits (its χ² reduced on this dataset, and of the fit as a whole its χ²,
// free parameters, AIC, BIC, how far its BIC is behind the best, its
// evidence, evaluations, time and whether it converged: those of a joint
// fit are of more data, so they are not compared); the values (the
// parameters of every result side by side with their errors, see
// estimateOf, boxed where a result differs from the best by more than
// their errors); and the curves
// (the rotation, dispersion and light of each result's first galaxy, with
// their bands of its posterior, see the server's /views/run-curves).
import { useState, type ReactNode } from 'react';
import { usePieces, useRunProductTexts, useRunCurves, useRuns, useSetupDescriptions, useSetupsObserved } from '../../api/queries';
import { duration, significant } from '../../components/format';
import { CurvePlot, type Curve } from '../../components/CurvePlot';
import { BoardBody, BoardTools, itemArrays, useBoardDisplay, type CubeView } from '../fit/Board';
import { NO_MARKS, type BoardModel, type Marks } from '../fit/BoardParts';
import { errorsText, estimateOf, fittedConfig, unitOf, withBands, type Estimate, type FitResult, type RunCurves } from '../fit/Results';
import { grouped } from '../../components/format';
import { unitText } from '../../components/units';

export interface CompareResult {
  // The run (its folder, relative to the workspace), its title, its colour
  // (of CSS), the index of its observation that fitted the dataset, and
  // whether it is left off the board and the curves
  run: string;
  title: string;
  colour: string;
  observation: number;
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
// (see fittedConfig), its evaluation there through its observation of the
// dataset (and why not), the reduced χ² of the dataset there, and the
// other datasets it fitted (their names; none in place: null)
interface Known {
  result: CompareResult;
  fit: FitResult | null;
  best: string | null;
  observed: ReturnType<typeof useSetupsObserved>[number];
  chi2: number | null;
  others: (string | null)[];
}

export function ComparePicture({ project, dataset, results }: { project: string; dataset: string; results: CompareResult[] }) {
  const [tab, setTab] = useState<Tab>('board');
  const runs = results.map((result) => result.run);
  const manifests = useRuns(runs);
  const best = manifests.map((manifest, i) => {
    const product = fittedConfig(manifest?.products ?? []);
    return product ? `${runs[i]}/${String(product.path)}` : null;
  });
  const fitTexts = useRunProductTexts(runs, 'fit_result');
  const setupTexts = useRunProductTexts(runs, 'setup');
  const observed = useSetupsObserved(results.map((result, i) => ({ path: best[i] ?? '', setup: best[i] ? null : undefined, observation: result.observation })));
  const known: Known[] = results.map((result, i) => {
    const merits = observed[i].data?.merits;
    return {
      result,
      fit: parsed<FitResult>(fitTexts[i]),
      best: best[i],
      observed: observed[i],
      chi2: merits?.observations[result.observation]?.reduced_chi2 ?? null,
      others: otherDatasets(parsed<{ file?: string; datasets?: (string | null)[] }>(setupTexts[i]), result.observation),
    };
  });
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
        {results.length === 0 ? (
          <p className="fx-cp-empty">No results yet: add the runs that fitted {dataset}.</p>
        ) : tab === 'board' ? (
          <CompareBoard known={known} name={`${projectName(project)}-${dataset}`} />
        ) : tab === 'merits' ? (
          <Merits known={known} dataset={dataset} />
        ) : tab === 'values' ? (
          <Values known={known} />
        ) : (
          <Curves known={known} />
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

// The other datasets of a run, as its setup named their pieces (see
// setup.json: their files, that of the setup itself of those in place, of
// none: null), but that of its observation of the dataset
function otherDatasets(sources: { file?: string; datasets?: (string | null)[] } | null, observation: number): (string | null)[] {
  return (sources?.datasets ?? [])
    .map((file, i) => (i === observation || file === null ? undefined : file === sources?.file ? null : (file.split('/').pop() ?? file).replace(/\.(yaml|json)$/, '')))
    .filter((name): name is string | null => name !== undefined);
}

// (the name of a project, of its path)
function projectName(project: string): string {
  return project.split('/').pop() ?? project;
}

// The best of the results that fitted the dataset alone (the least BIC),
// whose merits are comparable; none if none has one
function bestOf(known: Known[]): Known | null {
  const comparable = known.filter((k) => k.others.length === 0 && k.fit?.solutions[0]?.bic != null);
  return comparable.reduce<Known | null>((best, k) => (best === null || k.fit!.solutions[0].bic! < best.fit!.solutions[0].bic! ? k : best), null);
}

// ---------------------------------------------------------------------------
// The board

function CompareBoard({ known, name }: { known: Known[]; name: string }) {
  const display = useBoardDisplay();
  const [view, setView] = useState<CubeView>('channels');
  const [marks, setMarks] = useState<Marks>(NO_MARKS);
  const shown = known.filter((k) => !k.result.hidden);
  const ready = shown.filter((k) => k.observed.data && k.observed.data.observation === k.result.observation);
  // (all on the grid of the first: the same dataset)
  const shape = ready[0]?.observed.data?.arrays.find((array) => array.kind === 'model')?.shape.join();
  const models: BoardModel[] = ready
    .filter((k) => k.observed.data!.arrays.find((array) => array.kind === 'model')?.shape.join() === shape)
    .map((k) => ({ key: k.result.run, name: k.result.title, colour: k.result.colour, chi2: k.chi2, observed: k.observed.data!, items: itemArrays(k.observed.data!) }));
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
        <span className="fx-faint fx-small">
          {shown.length === 0 ? 'Every result is hidden.' : `${models.length} of ${known.length} results on the board${known.length > shown.length ? `, ${known.length - shown.length} hidden` : ''}`}
          {waiting.length > 0 && ` · evaluating ${waiting.map((k) => k.result.title).join(', ')}…`}
        </span>
        <BoardTools display={display} models={models} name={name} view={models[0]?.items.some((item) => item.model.shape[2] > 1) ? view : 'maps'} />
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
        <BoardBody models={models} data="Dataset" display={display} view={view} onView={setView} marks={marks} onMarks={(change) => setMarks((current) => change(current))} />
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

function Merits({ known, dataset }: { known: Known[]; dataset: string }) {
  const best = bestOf(known);
  const bestBic = best?.fit?.solutions[0]?.bic ?? null;
  return (
    <div className="fx-card">
      <div className="fx-card-head">
        <h2>Merits</h2>
        <span className="fx-faint fx-small">of the same dataset: comparable</span>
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
          <tbody>
            {known.map((k) => {
              const solution = k.fit?.solutions[0];
              const evidence = k.fit?.evidence;
              return (
                <tr key={k.result.run} data-hidden={k.result.hidden || undefined}>
                  <td>
                    <ResultName result={k.result} />
                    {k === best && known.length > 1 && <span className="fx-cp-best">BEST</span>}
                  </td>
                  <td className="fx-num">{k.chi2 !== null ? significant(k.chi2, 4) : k.observed.isPending && k.best ? '…' : '—'}</td>
                  {k.others.length > 0 ? (
                    <td className="fx-num fx-faint fx-cp-joint" colSpan={5}>
                      also fitted {k.others.map((other) => other ?? 'a dataset in place').join(', ')}: its χ², AIC and BIC are of all of them, so they are not compared here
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
                  <td className="fx-num">{evidence ? `${significant(evidence.log_z, 6)}${evidence.log_z_error != null ? ` ± ${significant(evidence.log_z_error, 2)}` : ''}` : <span className="fx-faint">—</span>}</td>
                  <td className="fx-num">{k.fit ? grouped(k.fit.nevals) : '—'}</td>
                  <td className="fx-num">{k.fit ? duration(k.fit.time) : '—'}</td>
                  <td title={k.fit && !k.fit.success ? k.fit.message : undefined}>{k.fit ? k.fit.success ? 'converged' : <span className="fx-cp-flag">▲ not converged</span> : '—'}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="fx-cp-note">ΔBIC is against the best of the results that fitted {dataset} alone; ln Z is of nested samplers. χ²ᵣ is of {dataset} alone, for every result.</p>
    </div>
  );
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

function Values({ known }: { known: Known[] }) {
  // (the titles of the parameters, as the library describes the best fit
  // of each result)
  const pieces = usePieces(known.map((k) => k.best));
  const descriptions = useSetupDescriptions(known.map((k, i) => ({ path: k.best ?? '', setup: (pieces[i] as Record<string, unknown> | undefined) ?? undefined })));
  const titles = new Map<string, string>();
  for (const description of descriptions) for (const parameter of (description?.parameters ?? []) as { name: string; title?: string | null }[]) if (parameter.title && !titles.has(parameter.name)) titles.set(parameter.name, parameter.title);
  const names: string[] = [];
  for (const k of known) for (const name of Object.keys(k.fit?.solutions[0]?.elements ?? {})) if (!names.includes(name)) names.push(name);
  const reference = bestOf(known) ?? known.find((k) => k.fit?.solutions[0]) ?? null;
  const cell = (k: Known, name: string): ReactNode => {
    const solution = k.fit?.solutions[0];
    if (!solution || !(name in solution.elements)) return <span className="fx-faint">—</span>;
    const unit = unitText(unitOf(k.fit!.units, name) ?? null);
    if (!(name in solution.free)) return <span className="fx-faint">{significant(solution.elements[name], 4)}</span>;
    const estimate = estimateOf(k.fit!, name);
    const text = (
      <>
        {significant(estimate.value, 4)}
        <small>{errorsText(estimate)}</small>
      </>
    );
    const theirs = reference?.fit;
    const differs = theirs && k !== reference && name in theirs.solutions[0].free && apart(estimate, estimateOf(theirs, name));
    return <span className={differs ? 'fx-cp-differs' : undefined} title={differs ? `differs from ${reference!.result.title} by more than their errors` : unit ? unit : undefined}>{text}</span>;
  };
  return (
    <div className="fx-card">
      <div className="fx-card-head">
        <h2>Values</h2>
        <span className="fx-faint fx-small">the best fit ± its error (of samplers, the median and the range of 68% of the samples); a box where a result differs from {reference ? reference.result.title : 'the best'} by more than their errors</span>
      </div>
      <div className="fx-cp-table">
        <table className="fx-cp-values">
          <thead>
            <tr>
              <th>Parameter</th>
              {known.map((k) => (
                <th key={k.result.run} className="fx-num" data-hidden={k.result.hidden || undefined}>
                  <ResultName result={k.result} />
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {names.map((name) => {
              const unit = known.map((k) => k.fit && unitOf(k.fit.units, name)).find(Boolean);
              return (
                <tr key={name}>
                  <td>
                    {titles.get(name.split('[', 1)[0]) ?? name} <small className="fx-faint">{titles.has(name.split('[', 1)[0]) ? name : ''}</small>
                    {unit && <small className="fx-faint"> {unitText(unit)}</small>}
                  </td>
                  {known.map((k) => (
                    <td key={k.result.run} className="fx-num" data-hidden={k.result.hidden || undefined}>
                      {cell(k, name)}
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="fx-cp-note">The parameters of every result; — where a model has no such parameter. Fixed values are greyed, without errors.</p>
    </div>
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

function Curves({ known }: { known: Known[] }) {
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
// each component, e.g. rotation_disk), in its colour, with their bands
function familyCurves(info: RunCurves, prefix: string, result: CompareResult, named: boolean): Curve[] {
  const names = Object.keys(info.curves).filter((name) => (name === prefix || name.startsWith(`${prefix}_`)) && !name.includes(':'));
  const curves = names.map(
    (name): Curve => ({
      name: `${result.run}:${name}`,
      label: [named ? result.title : null, names.length > 1 || !named ? name.slice(prefix.length + 1) || prefix : null].filter(Boolean).join(' · '),
      colour: result.colour,
      values: info.curves[name],
      radius: info.curves.radius,
      width: 2,
    }),
  );
  // (their bands, of the names of the server's curves)
  return withBands(
    curves.map((curve) => ({ ...curve, name: curve.name.slice(result.run.length + 1) })),
    info,
  ).map((curve) => ({ ...curve, name: `${result.run}:${curve.name}` }));
}
