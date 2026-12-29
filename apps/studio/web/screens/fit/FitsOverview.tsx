// The fits of the project at a glance, and the fitters they can share: a
// tab of each, which the page remembers, each with how many there are. A
// fit (a setup): what it fits (its galaxies and the data of its
// observations) and with what (its fitter, a link to it if it is shared),
// how many runs it has, the lowest χ² reduced and BIC of its runs (which
// run it is of, and that of the latest, on hover); its latest run (when it
// started, then its state as a sign, in words on hover, with how long it
// took; while it runs, how far it is: a bar filled to its fraction, of a
// fitter of a fixed length, else a moving one; and a pen if its recipe
// changed since, how on hover), and beside it what runs the fit, and while
// it runs pauses it (if it can go on) or stops it. A fitter: its type and
// what kind of fitter that is, the options it gives, how many fits use it
// and when its file last changed. A sign after a name says the worst of its
// problems, as the library finds them, all of them on hover; a click on the
// head of a column sorts by it (e.g. by the data: the fits of the same data
// together), as the page remembers. Each opens from its row.
import { upperFirst } from '@mantine/hooks';
import { useMemo } from 'react';
import { datasetOf, IN_PLACE, itemLabel, itemsOf } from '@/entities/fit/recipe';
import {
  hasConverged,
  runState,
  useChangeTexts,
  useFitRuns,
  useResultGlances,
  useSharedChanges,
  type FitResultGlance,
  type RunEntry,
} from '@/entities/fit/runs';
import { comparedRuns } from '@/entities/fit/shownRuns';
import { isObject, titleOf, type Defs } from '@/entities/library/schema';
import { overviewOf } from '@/entities/project/navigation';
import { go, usePlace, useProjectPath } from '@/entities/project/place';
import {
  BlockLink,
  BlockRow,
  BlockTable,
  NoValue,
  problemsOf,
  TimeCell,
  timeOf,
  useReportRow,
  type Column,
  type RowValues,
  type TableRow,
} from '@/features/blocks/BlockTable';
import { fitterOptionsText } from '@/features/options/fitterOptions';
import {
  useBlockPath,
  useDevices,
  useFitterKinds,
  useFitterProblems,
  useEndPause,
  usePiece,
  useProject,
  useRecipeChangesSince,
  useReferences,
  useRun,
  useRunProgress,
  useSchema,
  useSetupDescription,
  useSubmitJob,
  type FitReport,
} from '@/shared/api/queries';
import { duration, grouped, significant, when } from '@/shared/lib/format';
import { hasError, type Problem } from '@/shared/lib/problems';
import { IconButton } from '@/shared/ui/button/IconButton';
import { PauseIcon, PenIcon, PlayIcon, StopIcon } from '@/shared/ui/icons/icons';
import { NumberCell } from '@/shared/ui/table/Table';
import { Cut } from '@/shared/ui/text/truncate';
import { Tabs } from '@/shared/ui/view/Tabs';
import { ViewBar } from '@/shared/ui/view/ViewTabs';
import { deviceRefusal } from './draft/DeviceMenu';
import { RunSign, useCanGoOn, useResume, useStop } from './run/RunActions';

// The folders of the section, a tab each
type Folder = 'setups' | 'fitters';

const TABS: { key: Folder; title: string }[] = [
  { key: 'setups', title: 'Fits' },
  { key: 'fitters', title: 'Fitters' },
];

export function FitsOverview() {
  const project = useProjectPath();
  const { screen } = usePlace();
  const info = useProject(project).data;
  const pieces = info?.pieces ?? {};
  const tab =
    TABS.find((each) => screen.kind === 'section' && each.key === screen.folder) ?? TABS[0];
  return (
    <section className="screen">
      <ViewBar>
        <Tabs
          label="The blocks of the section"
          items={TABS.map(({ key, title }) => ({
            value: key,
            label: title,
            count: (pieces[key] ?? []).length,
          }))}
          value={tab.key}
          onChange={(folder) => go(overviewOf(folder))}
        />
      </ViewBar>
      {tab.key === 'setups' ? (
        <FitTable project={project} fits={pieces.setups ?? []} />
      ) : (
        <FitterTable
          project={project}
          names={pieces.fitters ?? []}
          modified={info?.modified.fitters ?? {}}
        />
      )}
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
  { key: 'chi2', title: 'Best χ²ᵣ', by: 'the lowest χ² reduced of its runs', numeric: true },
  { key: 'bic', title: 'Best BIC', by: 'the lowest BIC of its runs', numeric: true },
  { key: 'latest', title: 'Latest run', by: 'when its latest run started', downFirst: true },
];

export function FitTable({ project, fits }: { project: string; fits: string[] }) {
  const defs = useSchema().data?.$defs as Defs | undefined;
  const info = useProject(project).data;
  // (the times of the pieces of the project: a recipe that names one
  // changes as it changes)
  const version = JSON.stringify(info?.modified ?? {});
  return (
    <BlockTable id="fits" columns={FIT_COLUMNS} names={fits} none="No fits yet">
      {(row) => (
        <FitRow
          project={project}
          defs={defs}
          fitters={info?.pieces.fitters ?? []}
          version={version}
          {...row}
        />
      )}
    </BlockTable>
  );
}

// The longest list of the galaxies or the data of a fit shown whole
// (characters)
const LIST_CAP = 26;

function FitRow({
  project,
  name,
  defs,
  fitters,
  version,
  focus,
  onValues,
}: { project: string; defs: Defs | undefined; fitters: string[]; version: string } & TableRow) {
  const path = useBlockPath(project, 'setups', name);
  const piece = usePiece(path).data;
  const setup = isObject(piece) ? piece : undefined;
  const described = useSetupDescription(path, setup);
  const problems = (described.data?.problems ?? []) as Problem[];
  const entries = useFitRuns(project, name, path);
  const latest = entries.at(-1) ?? null;
  const manifest = useRun(latest?.run ?? null).data;
  const results = useResultGlances(entries.map((entry) => entry.run ?? ''));
  const state = latest ? runState(latest, manifest?.status, results.at(-1) ?? null) : null;
  const running = state?.state === 'running' || state?.state === 'queued';
  // (its runs compared: the last with a result, and of those that could be
  // better the ones that fit the same data the same way)
  const last = results.findLastIndex((result) => result != null);
  const better = betterThan(results, last);
  const changesSince = useRecipeChangesSince(
    entries[last]?.run ?? null,
    better.map((i) => entries[i].run ?? ''),
  );
  const alike = better.filter((_, i) =>
    changesSince[i]?.every((change) => !DATA_SECTIONS.has(change.path[0])),
  );
  const compared = comparedRuns(
    (last < 0 ? [] : [last, ...alike]).map((i) => ({
      entry: entries[i],
      result: results[i]!,
      converged: hasConverged(results[i]!),
    })),
  );
  const lowest = { chi2: lowestOf(compared, 'chi2'), bic: lowestOf(compared, 'bic') };
  const isFinding = results.includes(undefined) || changesSince.includes(undefined);
  // (how it ended is known once its result is read too)
  const isRead =
    running || latest?.run == null || (manifest !== undefined && results.at(-1) !== undefined);
  const none = <NoValue reading={setup === undefined} />;
  const progress = useRunProgress(latest?.run ?? null);
  const ended = latest?.run && !running ? latest.run : null;
  const changes = useChangeTexts(path, ended, version);
  // (its runs share their data and their model)
  const shared = useSharedChanges(project, path, entries);
  const submit = useSubmitJob();
  const stop = useStop(latest);
  const endPause = useEndPause();
  // (a run that runs, if it can go on once it is paused, and one paused)
  const products = manifest?.products ?? [];
  const canPause = useCanGoOn(latest?.isRunning ? latest.run : null, products);
  const paused = state?.state === 'paused' ? (latest?.run ?? null) : null;
  const resume = useResume(paused, 'paused', products);
  const devices = useDevices().data;

  const options = setup ?? {};
  const galaxies = itemsOf(options, 'galaxies').map(itemLabel).join(', ');
  const data = itemsOf(options, 'observations')
    .map((_, i) => {
      const dataset = datasetOf(options, i);
      return typeof dataset === 'string' ? dataset : isObject(dataset) ? IN_PLACE : 'none';
    })
    .join(', ');
  const fitter = options.fitter;
  const fitterType =
    typeof fitter === 'string'
      ? null
      : isObject(fitter) && typeof fitter.type === 'string'
        ? fitter.type
        : null;
  const fitterSort =
    typeof fitter === 'string' ? fitter : fitterType ? titleOf(defs, 'fitter', fitterType) : null;
  const created = manifest?.created ?? latest?.job?.created ?? null;
  const row = useMemo<RowValues>(
    () => ({
      name,
      galaxies,
      data,
      fitter: fitterSort,
      runs: entries.length,
      latest: timeOf(created),
      chi2: lowest.chi2?.value ?? null,
      bic: lowest.bic?.value ?? null,
    }),
    [
      name,
      galaxies,
      data,
      fitterSort,
      entries.length,
      created,
      lowest.chi2?.value,
      lowest.bic?.value,
    ],
  );
  useReportRow(name, row, onValues);
  const errors = hasError(problems);
  // (why it cannot run, e.g. no data; null if it can)
  const refusal =
    shared !== null && shared.changed.length > 0
      ? `its data or its model changed since ${shared.since}`
      : (described.data?.fit_refusal ?? deviceRefusal(options, devices));
  const failed = (submit.error ?? stop?.error ?? resume?.error ?? endPause.error)?.message;
  const number = (merit: Merit, text: (v: number) => string) => {
    const least = lowest[merit];
    if (least === null || isFinding) return <NoValue reading={isFinding} />;
    const ofLast = results[last]?.[merit] ?? null;
    const note =
      least.entry === entries[last] || ofLast === null
        ? ''
        : `\nThe latest, ${runName(entries[last])}: ${text(ofLast)}`;
    return <span title={`${upperFirst(runName(least.entry))}${note}`}>{text(least.value)}</span>;
  };
  return (
    <BlockRow
      project={project}
      folder="setups"
      name={name}
      focus={focus}
      problems={problems}
      actions={
        // (Stop in the second place, never where Run was pressed)
        <span className="fits-keys">
          {latest && stop ? (
            <>
              {canPause ? (
                <IconButton
                  label={`Pause ${runName(latest)}`}
                  title={failed}
                  disabled={stop.isAsked}
                  onClick={() => stop.onStop(true)}
                >
                  <PauseIcon />
                </IconButton>
              ) : (
                <span />
              )}
              <IconButton
                label={`Stop ${runName(latest)}`}
                title={failed}
                onClick={() => stop.onStop()}
              >
                <StopIcon />
              </IconButton>
            </>
          ) : latest && paused !== null && resume ? (
            <>
              <IconButton
                label={`Resume ${runName(latest)}`}
                title={failed}
                disabled={resume.isPending}
                onClick={resume.onResume}
              >
                <PlayIcon />
              </IconButton>
              <IconButton
                label={`Stop ${runName(latest)}`}
                title={failed}
                disabled={endPause.isPending}
                onClick={() => endPause.mutate(paused)}
              >
                <StopIcon />
              </IconButton>
            </>
          ) : (
            <IconButton
              label={`Run ${name}`}
              title={
                failed ??
                (errors
                  ? 'Its errors first'
                  : refusal !== null
                    ? upperFirst(refusal)
                    : 'Run it on the server')
              }
              bad={failed !== undefined}
              disabled={errors || refusal !== null || described.isPending || submit.isPending}
              onClick={() =>
                submit.mutate({ task: 'fit', options: { config: path }, preview: false })
              }
            >
              <PlayIcon />
            </IconButton>
          )}
        </span>
      }
    >
      <td>{galaxies ? <Cut max={LIST_CAP} title={galaxies} /> : none}</td>
      <td>{data ? <Cut max={LIST_CAP} title={data} /> : none}</td>
      <td>
        {typeof fitter === 'string' ? (
          <BlockLink folder="fitters" name={fitter} exists={fitters.includes(fitter)} />
        ) : fitterType ? (
          titleOf(defs, 'fitter', fitterType)
        ) : (
          none
        )}
      </td>
      <NumberCell>{entries.length}</NumberCell>
      <NumberCell>{number('chi2', (v) => significant(v, 4))}</NumberCell>
      <NumberCell>{number('bic', grouped)}</NumberCell>
      <td className="fits-latest">
        {latest && state && isRead ? (
          <span className="run-state">
            <span className="fits-when">{created && when(created)}</span>
            {state.state === 'running' ? (
              <Progress report={progress} />
            ) : (
              <RunSign
                {...state}
                note={
                  manifest &&
                  duration((Date.parse(manifest.updated) - Date.parse(manifest.created)) / 1000)
                }
              />
            )}
            {changes !== null && changes.all.length > 0 && (
              <span
                className="fits-changed"
                role="img"
                aria-label="Changed since"
                title={`Changed after ${runName(latest)}:\n${changes.all.join('\n')}`}
              >
                <PenIcon />
              </span>
            )}
          </span>
        ) : (
          <NoValue reading={!isRead} />
        )}
      </td>
    </BlockRow>
  );
}

// A run in a sentence (one that waits for its turn has no number yet)
const runName = ({ number }: RunEntry) => (number === null ? 'the waiting run' : `run ${number}`);

// The sections of a recipe that say what a model is compared with, and how
const DATA_SECTIONS = new Set<string | number>(['datasets', 'likelihoods']);

type Merit = 'chi2' | 'bic';

// The places of the results of the runs of a fit that could be better than
// one (its place; -1: none), over as many data values: of a lower χ² or
// BIC, or converged if it is not
function betterThan(results: (FitResultGlance | null | undefined)[], place: number): number[] {
  const one = results[place];
  if (!one) return [];
  const isLower = (a: number | null, b: number | null) => a !== null && (b === null || a < b);
  return results.flatMap((result, i) =>
    result &&
    result.ndata === one.ndata &&
    (isLower(result.chi2, one.chi2) ||
      isLower(result.bic, one.bic) ||
      (hasConverged(result) && !hasConverged(one)))
      ? [i]
      : [],
  );
}

// The lowest of a number of the results of runs, and the run that it is of
// (null: none has it)
function lowestOf(
  runs: { entry: RunEntry; result: FitResultGlance }[],
  merit: Merit,
): { entry: RunEntry; value: number } | null {
  const having = runs.flatMap(({ entry, result }) =>
    result[merit] === null ? [] : [{ entry, value: result[merit] }],
  );
  return having.reduce<(typeof having)[number] | null>(
    (least, run) => (least === null || run.value < least.value ? run : least),
    null,
  );
}

// How far a running fit is: a bar filled to its fraction, of a fitter of a
// fixed length, else a moving bar (of a fitter that stops at a tolerance,
// and of the uncertainty after it); in numbers on hover, with its time so
// far
function Progress({ report }: { report: FitReport | null }) {
  const fixed =
    report !== null && report.total !== null && report.done !== null && report.total > 0;
  const percent = fixed ? Math.floor((100 * report.done!) / report.total!) : 0;
  const done =
    report === null
      ? 'Starting'
      : fixed
        ? `${percent}%, ${grouped(report.done!)} of ${grouped(report.total!)} ${report.unit}`
        : `${report.stage === 'uncertainty' ? 'Uncertainty, ' : ''}${grouped(report.nevals)} evaluations`;
  return (
    <span
      className="fits-meter"
      title={report === null ? done : `${done}, ${duration(report.elapsed)}`}
      data-moving={!fixed || undefined}
      role="progressbar"
      aria-valuenow={fixed ? percent : undefined}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-label="How far the fit is"
    >
      <i style={fixed ? { width: `${percent}%` } : undefined} />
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

function FitterTable({
  project,
  names,
  modified,
}: {
  project: string;
  names: string[];
  modified: Record<string, string>;
}) {
  const defs = useSchema().data?.$defs as Defs | undefined;
  const kinds = useFitterKinds().data ?? [];
  return (
    <BlockTable id="fitters" columns={FITTER_COLUMNS} names={names} none="No fitters yet">
      {(row) => (
        <FitterRow
          project={project}
          defs={defs}
          kindOf={(type) => kinds.find((k) => k.type === type)?.family_title ?? null}
          modified={modified[row.name] ?? null}
          {...row}
        />
      )}
    </BlockTable>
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
  defs: Defs | undefined;
  // (the title of the family of a type of fitter)
  kindOf: (type: string) => string | null;
  modified: string | null;
} & TableRow) {
  const path = useBlockPath(project, 'fitters', name);
  const piece = usePiece(path).data;
  const options = isObject(piece) ? piece : undefined;
  const described = useFitterProblems(project, options);
  const problems = problemsOf(described);
  const uses = useReferences(path).data?.filter((r) => r.folder === 'setups').length ?? null;
  const type = typeof options?.type === 'string' ? options.type : null;
  const typeTitle = type ? titleOf(defs, 'fitter', type) : null;
  const kind = type ? kindOf(type) : null;
  const given = options ? fitterOptionsText(defs, options) : null;
  const time = timeOf(modified);
  const row = useMemo<RowValues>(
    () => ({ name, type: typeTitle, kind, options: given, used: uses, modified: time }),
    [name, typeTitle, kind, given, uses, time],
  );
  useReportRow(name, row, onValues);
  const none = <NoValue reading={options === undefined} />;
  return (
    <BlockRow project={project} folder="fitters" name={name} focus={focus} problems={problems}>
      <td>{typeTitle ?? none}</td>
      <td>{kind ?? none}</td>
      <td>{given ? <Cut max={OPTIONS_CAP} title={given} /> : none}</td>
      <NumberCell>{uses ?? none}</NumberCell>
      <TimeCell time={modified} />
    </BlockRow>
  );
}
