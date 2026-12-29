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
import { useChangeTexts, useSharedChanges } from '@/entities/fit/changedSince';
import { useFitterDescription, useSetupDescription } from '@/entities/fit/queries';
import { datasetOf } from '@/entities/fit/recipe/datasets';
import { IN_PLACE, itemLabel, itemsOf } from '@/entities/fit/recipe/items';
import { comparedRuns } from '@/entities/fit/shownRuns';
import { useDefs, useDevices, useLibrary } from '@/entities/library/queries';
import { isObject, titleOf, type Defs, type Options } from '@/entities/library/schema';
import { usePiece, usePiecesOf } from '@/entities/piece/queries';
import { overviewOf } from '@/entities/project/navigation';
import { go, usePlace, useProjectPath } from '@/entities/project/place';
import { useProject, useReferences } from '@/entities/project/queries';
import { useRunsOf, useStartRun, useStopRun } from '@/entities/run/queries';
import { hasConverged, hasResult, nameOf, signOf, type FittedRun } from '@/entities/run/states';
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
import type { AnyRun, FitProgress } from '@/shared/api/contract';
import { duration, grouped, significant, when } from '@/shared/lib/format';
import { hasError, type Problem } from '@/shared/lib/problems';
import { IconButton } from '@/shared/ui/button/IconButton';
import { PauseIcon, PenIcon, PlayIcon, StopIcon } from '@/shared/ui/icons/icons';
import { NumberCell } from '@/shared/ui/table/Table';
import { Cut } from '@/shared/ui/text/Cut';
import { ScreenFrame } from '@/shared/ui/view/ScreenFrame';
import { Tabs } from '@/shared/ui/view/Tabs';
import { ViewBar } from '@/shared/ui/view/ViewTabs';
import { deviceRefusal } from './draft/DeviceMenu';
import { RunSign, useResume, useStop } from './run/RunActions';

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
  const names = info?.names ?? {};
  const tab =
    TABS.find((each) => screen.kind === 'section' && each.key === screen.folder) ?? TABS[0];
  return (
    <ScreenFrame>
      <ViewBar>
        <Tabs
          label="The blocks of the section"
          items={TABS.map(({ key, title }) => ({
            value: key,
            label: title,
            count: (names[key] ?? []).length,
          }))}
          value={tab.key}
          onChange={(folder) => go(overviewOf(folder))}
        />
      </ViewBar>
      {tab.key === 'setups' ? (
        <FitTable project={project} fits={names.setups ?? []} />
      ) : (
        <FitterTable project={project} names={names.fitters ?? []} />
      )}
    </ScreenFrame>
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
  const defs = useDefs();
  const info = useProject(project).data;
  const pieces = usePiecesOf(project, 'setups');
  const setups = useMemo(
    () => new Map(pieces?.map(({ name, content }) => [name, content])),
    [pieces],
  );
  return (
    <BlockTable id="fits" columns={FIT_COLUMNS} names={fits} none="No fits yet">
      {(row) => (
        <FitRow
          project={project}
          setup={setups.get(row.name)}
          defs={defs}
          fitters={info?.names.fitters ?? []}
          {...row}
        />
      )}
    </BlockTable>
  );
}

const NO_RUNS: AnyRun[] = [];

// The longest list of the galaxies or the data of a fit shown whole
// (characters)
const LIST_CAP = 26;

function FitRow({
  project,
  name,
  setup,
  defs,
  fitters,
  focus,
  onValues,
}: {
  project: string;
  // Its recipe; undefined: not read yet, or it cannot be
  setup: Options | undefined;
  defs: Defs | undefined;
  fitters: string[];
} & TableRow) {
  const described = useSetupDescription(setup ? { project, name, content: setup } : null);
  const problems = (described.data?.problems ?? []) as Problem[];
  const known = useRunsOf(project, name);
  const runs = known ?? NO_RUNS;
  const latest = runs.at(-1) ?? null;
  // (its runs compared: the last with a result, and the others that fit the
  // same data the same way)
  const fitted = runs.filter(hasResult);
  const last = fitted.at(-1) ?? null;
  const compared = comparedRuns(
    fitted
      .filter((run) => run === last || isAlike(run, last))
      .map((run) => ({ run, converged: hasConverged(run) })),
  ).map(({ run }) => run);
  const lowest = { chi2: lowestOf(compared, 'reduced_chi2'), bic: lowestOf(compared, 'bic') };
  const none = <NoValue reading={setup === undefined} />;
  const changes = useChangeTexts(project, name, latest && 'updated' in latest ? latest.run : null);
  // (its runs share their data and their model)
  const shared = useSharedChanges(project, name, runs);
  const submit = useStartRun(project);
  const stop = useStop(latest);
  const resume = useResume(latest);
  const endPause = useStopRun();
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
  const created = latest !== null && 'created' in latest ? latest.created : null;
  const row = useMemo<RowValues>(
    () => ({
      name,
      galaxies,
      data,
      fitter: fitterSort,
      runs: runs.length,
      latest: timeOf(created),
      chi2: lowest.chi2?.value ?? null,
      bic: lowest.bic?.value ?? null,
    }),
    [name, galaxies, data, fitterSort, runs.length, created, lowest.chi2?.value, lowest.bic?.value],
  );
  useReportRow(name, row, onValues);
  const errors = hasError(problems);
  // (why it cannot run, e.g. no data; null if it can)
  const refusal =
    shared !== null && shared.changed.length > 0
      ? `its data or its model changed since ${shared.since}`
      : (described.data?.fit_problem ?? deviceRefusal(options, devices));
  const failed = (submit.error ?? stop?.error ?? resume?.error ?? endPause.error)?.message;
  const number = (least: Lowest | null, merit: Merit, text: (v: number) => string) => {
    if (least === null) return <NoValue reading={known === undefined} />;
    const ofLast = last?.statistics[merit] ?? null;
    const note =
      last === null || least.run === last || ofLast === null
        ? ''
        : `\nThe latest, ${runName(last)}: ${text(ofLast)}`;
    return <span title={`${nameOf(least.run)}${note}`}>{text(least.value)}</span>;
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
              {'progress' in latest && latest.can_resume ? (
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
          ) : latest?.state === 'paused' && resume ? (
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
                onClick={() => endPause.mutate({ run: latest.run })}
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
              onClick={() => submit.mutate(name)}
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
      <NumberCell>{runs.length}</NumberCell>
      <NumberCell>{number(lowest.chi2, 'reduced_chi2', (v) => significant(v, 4))}</NumberCell>
      <NumberCell>{number(lowest.bic, 'bic', grouped)}</NumberCell>
      <td className="fits-latest">
        {latest ? (
          <span className="run-state">
            <span className="fits-when">{created ? when(created) : <NoValue />}</span>
            {'progress' in latest || latest.state === 'starting' ? (
              <Progress report={'progress' in latest ? latest.progress : null} />
            ) : (
              <RunSign
                {...signOf(latest)}
                note={
                  'updated' in latest
                    ? duration((Date.parse(latest.updated) - Date.parse(latest.created)) / 1000)
                    : null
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
          <NoValue reading={known === undefined} />
        )}
      </td>
    </BlockRow>
  );
}

// A run in a sentence
const runName = (run: Pick<AnyRun, 'number'>) => nameOf(run).toLowerCase();

type Merit = 'reduced_chi2' | 'bic';
type Lowest = { run: FittedRun; value: number };

// Whether two runs fitted the same data the same way, over as many of
// their values, so that their merits can be compared
function isAlike(run: FittedRun, other: FittedRun | null): boolean {
  return (
    other !== null &&
    run.data_revision !== null &&
    run.data_revision === other.data_revision &&
    run.statistics.npoints === other.statistics.npoints
  );
}

// The run with the lowest of a merit (null: none has it)
function lowestOf(runs: FittedRun[], merit: Merit): Lowest | null {
  const having = runs.flatMap((run) => {
    const value = run.statistics[merit];
    return value === null ? [] : [{ run, value }];
  });
  return having.reduce<Lowest | null>(
    (least, one) => (least === null || one.value < least.value ? one : least),
    null,
  );
}

// How far a running fit is: a bar filled to its fraction, of a fitter of a
// fixed length, else a moving bar (of a fitter that stops at a tolerance,
// and of the uncertainty after it); in numbers on hover, with its time so
// far
function Progress({ report }: { report: FitProgress | null }) {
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

function FitterTable({ project, names }: { project: string; names: string[] }) {
  const info = useProject(project).data;
  const defs = useDefs();
  const kinds = useLibrary().data?.fitter_kinds ?? [];
  return (
    <BlockTable id="fitters" columns={FITTER_COLUMNS} names={names} none="No fitters yet">
      {(row) => (
        <FitterRow
          project={project}
          defs={defs}
          kindOf={(type) => kinds.find((k) => k.type === type)?.family_title ?? null}
          modified={info?.pieceOf('fitters', row.name)?.modified ?? null}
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
  const options = usePiece(project, 'fitters', name).data?.content;
  const described = useFitterDescription(options ? { project, content: options } : null);
  const problems = problemsOf({ ...described, data: described.data?.problems });
  const uses =
    useReferences(project, 'fitters', name)?.filter((r) => r.folder === 'setups').length ?? null;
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
