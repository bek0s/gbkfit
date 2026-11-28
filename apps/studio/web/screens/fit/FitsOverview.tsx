// The fits of the project at a glance, and the fitters they can share: a
// tab of each (see TableTabs), which the page remembers, each with how
// many there are. A fit (a setup): what it fits (its galaxies and the data
// of its observations) and with what (its fitter), how many runs it has,
// its latest run (its state, when it started and how long it took; while
// it runs, how far it is: a bar filled to its fraction, of a fitter of a
// fixed length, else a moving one; a sign when the fitter says it did not
// succeed, why on hover; whether its recipe changed since), the χ² reduced
// and the BIC of its latest result (while a run runs, of the one before,
// marked as its); what runs one, or stops the run of one that runs. A
// fitter: its type and what kind of fitter that is, the options it gives,
// how many fits use it and when its file last changed. A sign before a
// name says the worst of its problems, as the library finds them, all of
// them on hover; a click on the head of a column sorts by it (e.g. by the
// data: the fits of the same data together), as the page remembers. Each
// opens from its row.
import { useMemo } from 'react';
import { useFitterKinds, useFitterProblems, useJobProgress, usePiece, useProject, useReferences, useRun, useSchema, useSetupChanged, useSetupDescription, useStopJob, useSubmitJob, type FitReport } from '../../api/queries';
import { joinPath } from '../../components/FilePicker';
import { duration, significant, when } from '../../components/format';
import { ProblemSign, type Severity } from '../../components/Problems';
import { titleOf, type Defs } from '../../components/SchemaForm';
import { Button } from '../../components/ui/basics';
import { Cut } from '../../components/ui/cut';
import { sortedKeys, TableTabs, useRowFocus, type RowFocus, type Sort } from '../../components/ui/table';
import { BlockRow, ColumnHeads, problemsOf, useReportRow, useRowValues, type Column, type RowValues } from '../../shell/BlockTable';
import { useRemembered } from '../../shell/remember';
import { ScreenHead } from '../../shell/ScreenHead';
import { sectionNamed } from '../../shell/sections';
import { useStudio } from '../../studio';
import { problemText } from '../galaxy/Model';
import { isObject } from '../galaxy/options';
import { fitterOptionsText } from './fitter';
import { datasetOf, itemsOf } from './recipe';
import { runState, useFitRuns, useResultGlance } from './Runs';

// The folders of the section, a tab each
type Folder = 'setups' | 'fitters';

const TABS: { key: Folder; title: string; adds: string }[] = [
  { key: 'setups', title: 'Fits', adds: 'Add a fit' },
  { key: 'fitters', title: 'Fitters', adds: 'Add a fitter' },
];

export function FitsOverview() {
  const { project, startAdding } = useStudio();
  const info = useProject(project).data;
  const pieces = info?.pieces ?? {};
  const [shown, setShown] = useRemembered<Folder>('fit:tab', 'setups');
  if (project === null) return null;
  const tab = TABS.find((each) => each.key === shown) ?? TABS[0];
  return (
    <section className="screen fx-overview">
      <ScreenHead title={sectionNamed('fit').overview?.title ?? 'Fits'} />
      <div className="ov-scroll">
        <TableTabs
          label="The blocks of the section"
          tabs={TABS.map(({ key, title }) => ({ key, title, count: (pieces[key] ?? []).length }))}
          shown={tab.key}
          onShow={setShown}
          addLabel={tab.adds}
          onAdd={() => startAdding(tab.key)}
        />
        {tab.key === 'setups' ? <FitTable project={project} fits={pieces.setups ?? []} /> : <FitterTable project={project} names={pieces.fitters ?? []} modified={info?.modified.fitters ?? {}} />}
      </div>
    </section>
  );
}

// ---------------------------------------------------------------------------
// The fits

const FIT_COLUMNS: Column[] = [
  { key: 'name', title: 'Fit', by: 'name' },
  { key: 'galaxies', title: 'Galaxies', by: 'its galaxies' },
  { key: 'data', title: 'Datasets', by: 'the datasets it fits' },
  { key: 'fitter', title: 'Fitter', by: 'its fitter' },
  { key: 'runs', title: 'Runs', by: 'the number of its runs', numeric: true },
  { key: 'latest', title: 'Latest run', by: 'when its latest run started', downFirst: true },
  { key: 'chi2', title: 'χ²ᵣ', by: 'the χ² reduced of its latest result', numeric: true },
  { key: 'bic', title: 'BIC', by: 'the BIC of its latest result', numeric: true },
];

function FitTable({ project, fits }: { project: string; fits: string[] }) {
  const defs = useSchema().data?.$defs as Defs | undefined;
  const info = useProject(project).data;
  // (the times of the pieces of the project: a recipe that names one
  // changes as it changes)
  const version = JSON.stringify(info?.modified ?? {});
  const [sort, setSort] = useRemembered<Sort>('fits:sort', { column: 'name', down: false });
  const [values, report] = useRowValues();
  const sorted = sortedKeys(fits, values, sort);
  const focusOf = useRowFocus(sorted);
  if (fits.length === 0) return <p className="ov-empty">The project has no fit yet: a fit puts galaxies and observations together, with a fitter.</p>;
  return (
    <table className="ov-table fx-fits">
      <ColumnHeads columns={FIT_COLUMNS} sort={sort} onSort={setSort} unsorted={['Run or stop']} />
      <tbody>
        {sorted.map((name) => (
          <FitRow key={name} project={project} name={name} defs={defs} version={version} focus={focusOf(name)} onValues={report} />
        ))}
      </tbody>
    </table>
  );
}

// The longest list of the galaxies or the data of a fit shown whole
// (characters)
const LIST_CAP = 26;

function FitRow({ project, name, defs, version, focus, onValues }: { project: string; name: string; defs: Defs | undefined; version: string; focus: RowFocus; onValues: (name: string, row: RowValues | null) => void }) {
  const path = joinPath(project, `setups/${name}.yaml`);
  const piece = usePiece(path).data;
  const setup = isObject(piece) ? piece : undefined;
  const described = useSetupDescription(path, setup);
  const problems = (described.data?.problems ?? []) as { severity: Severity; message: string }[];
  const entries = useFitRuns(project, name, path);
  const latest = entries.at(-1) ?? null;
  const manifest = useRun(latest?.run ?? null).data;
  const state = latest ? runState(latest, manifest?.status) : null;
  const running = state?.state === 'running' || state?.state === 'queued';
  // (the result of the latest run, or while it runs, of the one before)
  const resultEntry = running ? (entries.at(-2) ?? null) : latest;
  const result = useResultGlance(resultEntry?.run ?? null);
  const progress = useJobProgress(running ? (latest?.job?.id ?? null) : null).data;
  const ended = latest?.run && !running ? latest.run : null;
  const changed = useSetupChanged(path, ended, version).data?.changed ?? null;
  const submit = useSubmitJob();
  const stop = useStopJob();

  const options = setup ?? {};
  const galaxies = itemsOf(options, 'galaxies').map((item) => item.name ?? item.piece ?? 'in place').join(', ');
  const data = itemsOf(options, 'observations')
    .map((_, i) => {
      const dataset = datasetOf(options, i);
      return typeof dataset === 'string' ? dataset : isObject(dataset) ? 'in place' : 'none';
    })
    .join(', ');
  const fitter = options.fitter;
  const fitterType = typeof fitter === 'string' ? null : isObject(fitter) && typeof fitter.type === 'string' ? fitter.type : null;
  const fitterSort = typeof fitter === 'string' ? fitter : fitterType ? titleOf(defs, 'fitter', fitterType) : null;
  const created = manifest?.created ?? latest?.job?.created ?? null;
  const row = useMemo<RowValues>(
    () => ({ name, galaxies, data, fitter: fitterSort, runs: entries.length, latest: created === null ? null : Date.parse(created), chi2: result?.chi2 ?? null, bic: result?.bic ?? null }),
    [name, galaxies, data, fitterSort, entries.length, created, result?.chi2, result?.bic],
  );
  useReportRow(name, row, onValues);
  const errors = problems.some((p) => p.severity === 'error');
  // (the numbers of the run before, while one runs: marked as its)
  const of = running && resultEntry ? <span className="fx-of" title={`Of run ${resultEntry.title}; ${latest?.title ?? ''} runs`}>{resultEntry.title}</span> : null;
  const number = (value: number | null | undefined, text: (v: number) => string) =>
    value === null || value === undefined ? (
      <span className="ov-faint">—</span>
    ) : (
      <>
        <span className={of ? 'ov-faint' : undefined}>{text(value)}</span>
        {of}
      </>
    );
  return (
    <BlockRow project={project} folder="setups" name={name} focus={focus} problems={problems.map((p) => ({ ...p, message: problemText(p.message) }))}>
      <td className="fx-small">{galaxies ? <Cut max={LIST_CAP} title={galaxies} /> : <span className="ov-faint">—</span>}</td>
      <td className="fx-small">{data ? <Cut max={LIST_CAP} title={data} /> : <span className="ov-faint">—</span>}</td>
      <td className="fx-small">
        {typeof fitter === 'string' ? (
          fitter
        ) : fitterType ? (
          <>
            {titleOf(defs, 'fitter', fitterType)} <span className="ov-faint">· in place</span>
          </>
        ) : (
          <span className="ov-faint">none</span>
        )}
      </td>
      <td className="ov-num">{entries.length}</td>
      <td>
        {latest && state ? (
          <span className="fx-state" data-state={state.state}>
            <span className="fx-state-sign">{state.sign}</span>
            {state.word}
            {/* (a run waiting for its folder has no number yet) */}
            {latest.title.startsWith('#') ? ` ${latest.title}` : ''}
            {state.state === 'complete' && result && !result.success && (
              <span className="fx-warn" title={result.message}>
                <ProblemSign severity="warning" />
              </span>
            )}
            {state.state === 'running' ? (
              <Progress report={progress ?? null} />
            ) : state.state === 'queued' ? null : (
              <span className="ov-faint">
                {created ? ` · ${when(created)}` : ''}
                {manifest ? ` · ${duration((Date.parse(manifest.updated) - Date.parse(manifest.created)) / 1000)}` : ''}
              </span>
            )}
            {changed && (
              <span className="fx-changed" title={`Its recipe, or a piece of it, changed after ${latest.title} ran`}>
                · changed since
              </span>
            )}
          </span>
        ) : (
          <span className="ov-faint fx-small">not run yet</span>
        )}
      </td>
      <td className="ov-num">{number(result?.chi2, (v) => significant(v, 4))}</td>
      <td className="ov-num">{number(result?.bic, (v) => Math.round(v).toLocaleString('en-GB').replace(/,/g, ' '))}</td>
      <td className="fx-act" onClick={(event) => event.stopPropagation()}>
        {running && latest?.job ? (
          <Button kind="small" onClick={() => stop.mutate(latest.job!.id)}>
            Stop
          </Button>
        ) : (
          <Button
            kind="small"
            disabled={fitter === undefined || errors || submit.isPending}
            title={fitter === undefined ? 'The fit needs a fitter' : errors ? 'Its errors first' : 'Runs it on the server (it waits if the server is busy)'}
            onClick={() => submit.mutate({ task: 'fit', options: { config: path }, preview: false })}
          >
            Run
          </Button>
        )}
      </td>
    </BlockRow>
  );
}

// How far a running fit is: a bar filled to its fraction, of a fitter of a
// fixed length (e.g. 31% · 6 240 of 20 000 steps), else a moving bar (of a
// fitter that stops at a tolerance, and of the uncertainty after it); its
// evaluations and its time so far
function Progress({ report }: { report: FitReport | null }) {
  if (report === null) return <span className="ov-faint"> · starting</span>;
  const count = (n: number) => n.toLocaleString('en-GB').replace(/,/g, ' ');
  const fixed = report.total !== null && report.done !== null && report.total > 0;
  const percent = fixed ? Math.floor((100 * report.done!) / report.total!) : 0;
  return (
    <span className="fx-progress" title={`Stage: ${report.stage}`}>
      <span className="fx-meter" data-moving={!fixed || undefined} role="progressbar" aria-valuenow={fixed ? percent : undefined} aria-valuemin={0} aria-valuemax={100} aria-label="How far the fit is">
        <i style={fixed ? { width: `${percent}%` } : undefined} />
      </span>
      {fixed ? (
        <>
          <span className="fx-percent">{percent}%</span>
          <span className="ov-faint">
            {' · '}
            {count(report.done!)} of {count(report.total!)} {report.unit} · {duration(report.elapsed)}
          </span>
        </>
      ) : (
        <span className="ov-faint">
          {report.stage === 'uncertainty' ? 'the uncertainty · ' : ''}
          {count(report.nevals)} evaluations · {duration(report.elapsed)}
        </span>
      )}
    </span>
  );
}


// ---------------------------------------------------------------------------
// The fitters

const FITTER_COLUMNS: Column[] = [
  { key: 'name', title: 'Fitter', by: 'name' },
  { key: 'type', title: 'Type', by: 'type' },
  { key: 'kind', title: 'Kind', by: 'kind of fitter' },
  { key: 'options', title: 'Options given', by: 'the options given' },
  { key: 'used', title: 'Used by', by: 'the number of fits that use it', numeric: true },
  { key: 'modified', title: 'Modified', by: 'when its file last changed', downFirst: true },
];

function FitterTable({ project, names, modified }: { project: string; names: string[]; modified: Record<string, string> }) {
  const defs = useSchema().data?.$defs as Defs | undefined;
  const kinds = useFitterKinds().data ?? [];
  const [sort, setSort] = useRemembered<Sort>('fitters:sort', { column: 'name', down: false });
  const [values, report] = useRowValues();
  const sorted = sortedKeys(names, values, sort);
  const focusOf = useRowFocus(sorted);
  if (names.length === 0) return <p className="ov-empty">None shared: each fit gives its own fitter.</p>;
  return (
    <table className="ov-table">
      <ColumnHeads columns={FITTER_COLUMNS} sort={sort} onSort={setSort} />
      <tbody>
        {sorted.map((name) => (
          <FitterRow key={name} project={project} name={name} defs={defs} kindOf={(type) => kinds.find((k) => k.type === type)?.family_title ?? null} modified={modified[name] ?? null} focus={focusOf(name)} onValues={report} />
        ))}
      </tbody>
    </table>
  );
}

// The longest list of the options of a fitter
const OPTIONS_CAP = 48;

function FitterRow({
  project,
  name,
  defs,
  kindOf,
  modified,
  focus,
  onValues,
}: {
  project: string;
  name: string;
  defs: Defs | undefined;
  // (the title of the family of a type of fitter)
  kindOf: (type: string) => string | null;
  modified: string | null;
  focus: RowFocus;
  onValues: (name: string, row: RowValues | null) => void;
}) {
  const path = joinPath(project, `fitters/${name}.yaml`);
  const piece = usePiece(path).data;
  const options = isObject(piece) ? piece : undefined;
  const described = useFitterProblems(project, options);
  const problems = problemsOf(described).map((p) => ({ ...p, message: problemText(p.message) }));
  const uses = useReferences(path).data?.filter((r) => r.folder === 'setups').length ?? null;
  const type = typeof options?.type === 'string' ? options.type : null;
  const typeTitle = type ? titleOf(defs, 'fitter', type) : null;
  const kind = type ? kindOf(type) : null;
  const given = options ? fitterOptionsText(defs, options) : null;
  const time = modified === null ? null : Date.parse(modified);
  const row = useMemo<RowValues>(() => ({ name, type: typeTitle, kind, options: given, used: uses, modified: time }), [name, typeTitle, kind, given, uses, time]);
  useReportRow(name, row, onValues);
  const dash = <span className="ov-faint">{options === undefined ? '…' : '—'}</span>;
  return (
    <BlockRow project={project} folder="fitters" name={name} focus={focus} problems={problems}>
      <td>{typeTitle ?? dash}</td>
      <td>{kind ?? dash}</td>
      <td className="fx-small">{given ? <Cut max={OPTIONS_CAP} title={given} /> : <span className="ov-faint">its defaults</span>}</td>
      <td className="ov-num">{uses ?? dash}</td>
      <td className="ov-time">{modified === null ? dash : when(modified)}</td>
    </BlockRow>
  );
}
