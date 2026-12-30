// The screen of a comparison, i.e. of the results of several fits side by side (comparisons/<name>,
// see comparison.ts).
//
// The sheet has the datasets that the results fitted, each with a picture, and the results. A
// result is the best fit of a run. It has a colour of its own, which its pictures and curves have
// too. Its text gives its fit and number, its reduced χ², how far its BIC is behind the best of
// those that fitted the same data, its fitter, when it ran and how it ended. A BIC of other data,
// e.g. of a joint fit, does not compare. A button hides the result from the pictures. Its menu
// opens its run or takes it out of the comparison.
//
// Another menu adds a result from the runs of the project, by fit. Runs without a result, e.g.
// those that still run or that failed, cannot be added yet.
//
// The pictures show the results against their data (see CompareBoard). Save, also Ctrl+S, writes
// the edits to the file.
import { useMemo, useState } from 'react';
import { runsOfComparison, comparisonOf, resultColour } from '@/entities/comparison/comparison';
import { datasetNames, datasetsOf } from '@/entities/run/datasets';
import { runFileName, runTitle, shortTitles } from '@/entities/run/names';
import { useDefs } from '@/entities/library/queries';
import { titled, titleOf, type Defs } from '@/entities/library/schema';
import { usePiece } from '@/entities/piece/queries';
import { inProject, inWorkspace } from '@/entities/project/paths';
import { go, useProjectPath } from '@/entities/location/pageLocation';
import { bicBehind } from '@/entities/run/merits';
import { useRuns } from '@/entities/run/queries';
import { hasResult, signOf, warningsOfFit } from '@/entities/run/states';
import { usePieceHead } from '@/features/pieces/PieceMenu';
import { ScreenHead } from '@/features/pieces/ScreenHead';
import { useEditedPiece } from '@/features/drafts/useEditedPiece';
import { DatasetThumbnail } from '@/features/viewers/DatasetThumbnail';
import type { AnyRun } from '@/shared/api/contract';
import { grouped, significant, when } from '@/shared/lib/format';
import type { Problem } from '@/shared/lib/problems';
import { Button } from '@/shared/ui/button/Button';
import { EyeButton } from '@/shared/ui/button/EyeButton';
import { IconButton } from '@/shared/ui/button/IconButton';
import { MoreIcon } from '@/shared/ui/icons/icons';
import { Menu } from '@/shared/ui/overlay/Menu';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { AddMenu, nothingToAdd } from '@/shared/ui/sheet/AddMenu';
import { Part, PartsSection, PartHead } from '@/shared/ui/sheet/Part';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { Empty } from '@/shared/ui/state/Empty';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { ScreenFrame, ScreenState } from '@/shared/ui/view/ScreenFrame';
import { CompareBoard } from './CompareBoard';
import styles from './CompareScreen.module.css';
import type { CompareResult } from './results';
import { Warned } from './Warned';

// A result of the comparison. `run` is the folder of its run, relative to the project. `fitted` is
// the run, null if the project has no such run.
interface Result {
  run: string;
  colour: string;
  fitted: AnyRun | null;
}

export function CompareScreen({ name }: { name: string }) {
  const project = useProjectPath();
  const edited = useEditedPiece(project, 'comparisons', name);
  const head = usePieceHead(project, 'comparisons', name);
  const defs = useDefs();
  const runs = runsOfComparison(edited.options);
  const known = useRuns(project);
  // The runs whose results are hidden from the pictures. The file does not have them.
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const results = runs.map((run, i): Result => ({
    run,
    colour: resultColour(i),
    fitted: known?.find((one) => one.id === inWorkspace(run, project)) ?? null,
  }));
  const found = results.flatMap((r) => (r.fitted ? [{ ...r, fitted: r.fitted }] : []));
  const datasets = datasetNames(found.map((r) => r.fitted));
  const short = shortTitles(found.map((r) => r.fitted));
  const shown = found.map(({ run, colour, fitted: f }, i): CompareResult => ({
    run: f,
    title: runTitle(f),
    short: short[i],
    name: runFileName(f),
    colour,
    datasets: datasetsOf(f),
    isHidden: hidden.has(run),
  }));
  // A problem is shown at the line of its result, e.g. that the run is gone
  const isRead = known !== undefined;
  const resultsKey = JSON.stringify(results);
  const problems = useMemo(
    () =>
      results.flatMap(({ fitted: run }, i): Problem[] =>
        run === null
          ? isRead
            ? [{ severity: 'error', path: ['runs', i], message: 'The project has no such run' }]
            : []
          : (hasResult(run) ? warningsOfFit(run) : []).map(({ message }) => ({
              severity: 'warning',
              path: ['runs', i],
              message,
            })),
      ),
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- the list of results is always new
    [resultsKey, isRead],
  );
  return (
    <ProblemsProvider problems={problems}>
      <ScreenFrame>
        <ScreenHead title={head.title} saving={edited} menu={head.menu} />
        <ScreenState
          error={edited.error?.message}
          reading={!(edited.options && known) && 'the comparison'}
        />
        {edited.options && known && (
          <SheetLayout
            sheet={
              <Sheet label="The comparison">
                <ComparedDatasets
                  project={project}
                  datasets={datasets}
                  pieces={edited.pieces.datasets ?? []}
                  runs={found.map((r) => r.fitted)}
                  defs={defs}
                />
                <ComparedResults
                  project={project}
                  results={results}
                  several={datasets.length > 1}
                  known={known}
                  hidden={hidden}
                  defs={defs}
                  onHide={(run) =>
                    setHidden((h) =>
                      h.has(run) ? new Set([...h].filter((r) => r !== run)) : new Set([...h, run]),
                    )
                  }
                  onChange={(next) => edited.set(comparisonOf(next))}
                />
              </Sheet>
            }
            picture={
              shown.length ? (
                <CompareBoard name={name} datasets={datasets} results={shown} />
              ) : (
                isRead && <Empty>No results yet</Empty>
              )
            }
          />
        )}
      </ScreenFrame>
    </ProblemsProvider>
  );
}

// The datasets that the results fitted. Each has a picture, its kind, and how many results fitted
// it, if not all did. A dataset that is a piece of the project can be opened.
function ComparedDatasets({
  project,
  datasets,
  pieces,
  runs,
  defs,
}: {
  project: string;
  datasets: string[];
  pieces: string[];
  runs: AnyRun[];
  defs: Defs | undefined;
}) {
  return (
    <PartsSection title="Datasets" empty={datasets.length === 0}>
      {datasets.map((name) => {
        const count = runs.filter((run) => datasetNames([run]).includes(name)).length;
        return (
          <Dataset
            key={name}
            project={project}
            name={name}
            isPiece={pieces.includes(name)}
            count={count === runs.length ? null : `${count} of ${runs.length} results`}
            defs={defs}
          />
        );
      })}
    </PartsSection>
  );
}

function Dataset({
  project,
  name,
  isPiece,
  count,
  defs,
}: {
  project: string;
  name: string;
  isPiece: boolean;
  count: string | null;
  defs: Defs | undefined;
}) {
  const type = usePiece(project, 'datasets', isPiece ? name : null).data?.content.type;
  const kind = typeof type === 'string' ? titled(defs, 'dataset', type).label : null;
  const open = () => go({ kind: 'piece', folder: 'datasets', name });
  return (
    <Part>
      <PartHead
        kind="dataset"
        name={name}
        type={[kind, count].filter(Boolean).join(', ')}
        picture={
          <DatasetThumbnail
            project={project}
            dataset={isPiece ? name : null}
            label={name}
            size={26}
          />
        }
        open={false}
        foldable={false}
        onFold={() => isPiece && open()}
        eye={null}
        end={
          isPiece && (
            <Button kind="text" title={`Open ${name}`} onClick={open}>
              Open
            </Button>
          )
        }
      />
    </Part>
  );
}

// The results of the comparison, each in its colour (see the top of this file), and the menu that
// adds one
function ComparedResults({
  project,
  results,
  several,
  known,
  hidden,
  defs,
  onHide,
  onChange,
}: {
  project: string;
  results: Result[];
  // Whether the results fitted several datasets
  several: boolean;
  // The runs of the project, which can be added
  known: AnyRun[];
  hidden: Set<string>;
  defs: Defs | undefined;
  onHide: (run: string) => void;
  onChange: (runs: string[]) => void;
}) {
  const runs = results.map((r) => r.run);
  const fitted = results.flatMap((r) => r.fitted ?? []);
  // The runs that can be added, by fit. Runs without a result are in the menu too, but grey.
  const left = known
    .filter((run) => !runs.includes(inProject(run.id, project)))
    .sort((a, b) => createdOf(b).localeCompare(createdOf(a)));
  const adds = [...new Set(left.map((run) => run.setup))].flatMap((setup) =>
    left
      .filter((run) => run.setup === setup)
      .map((run): MenuEntry => ({
        label: runTitle(run),
        description: [
          datasetNames([run]).join(' + '),
          createdOf(run) && when(createdOf(run)),
          run.state === 'complete'
            ? null
            : hasResult(run)
              ? 'stopped before its end'
              : signOf(run).word.toLowerCase(),
        ]
          .filter(Boolean)
          .join(', '),
        disabled: !hasResult(run),
        onClick: () => onChange([...runs, inProject(run.id, project)]),
      })),
  );
  return (
    <PartsSection
      title="Results"
      empty={results.length === 0}
      add={
        <AddMenu
          label="Add a result"
          width={340}
          entries={
            adds.length
              ? adds
              : nothingToAdd(known.length ? 'Every run of the project is in it' : 'No runs yet')
          }
        />
      }
    >
      {results.map((result, i) => (
        <ProblemField key={result.run} path={['runs', i]} label={titleOfResult(result)}>
          <ResultLine
            result={result}
            several={several}
            behind={result.fitted && bicBehind(result.fitted, fitted)}
            isHidden={hidden.has(result.run)}
            defs={defs}
            onHide={() => onHide(result.run)}
            onRemove={() => onChange(runs.filter((run) => run !== result.run))}
          />
        </ProblemField>
      ))}
    </PartsSection>
  );
}

// When a run was made. Empty if the run does not say.
const createdOf = (run: AnyRun) => ('created' in run ? run.created : '');

// The title of a result. If its run is gone, it is the folder of the run.
function titleOfResult({ run, fitted }: Result): string {
  return fitted ? runTitle(fitted) : run;
}

function ResultLine({
  result,
  several,
  behind,
  isHidden,
  defs,
  onHide,
  onRemove,
}: {
  result: Result;
  several: boolean;
  // How far the BIC is behind the best of those that it compares with. Null if it compares with
  // none.
  behind: number | null;
  isHidden: boolean;
  defs: Defs | undefined;
  onHide: () => void;
  onRemove: () => void;
}) {
  const { fitted: run } = result;
  const fit = run && hasResult(run) ? run : null;
  const wrong = fit ? warningsOfFit(fit) : [];
  const chi2 = fit?.statistics.reduced_chi2 ?? null;
  const title = titleOfResult(result);
  return (
    <div className={styles.result} data-hidden={isHidden || undefined}>
      <i className={styles.dot} style={{ background: result.colour }} aria-hidden="true" />
      <div className={styles.text}>
        <b>{title}</b>
        {run && several && (
          <span>{datasetNames([run]).join(' + ') || 'Its data are not known'}</span>
        )}
        {run && !fit && (
          <span>No result{run.state !== 'complete' && `, ${signOf(run).word.toLowerCase()}`}</span>
        )}
        {fit && (
          <span
            title={behind === null ? undefined : 'ΔBIC: of the results that fitted the same data'}
          >
            {chi2 !== null && `χ²ᵣ ${significant(chi2, 4)}, `}
            {behind !== null &&
              (Math.round(behind) === 0 ? 'best, ' : `ΔBIC +${grouped(behind)}, `)}
            {wrong.length ? <Warned warnings={wrong} /> : 'converged'}
          </span>
        )}
        {run === null ? (
          <span className={styles.gone}>The project has no such run</span>
        ) : (
          <span>
            {[fit && titleOf(defs, 'fitter', fit.fitter), createdOf(run) && when(createdOf(run))]
              .filter(Boolean)
              .join(', ')}
          </span>
        )}
      </div>
      {run && <EyeButton what={title} isHidden={isHidden} onClick={onHide} />}
      <Menu
        label={title}
        side="end"
        entries={[
          ...(run
            ? [
                {
                  label: 'Open run',
                  onClick: () =>
                    go({ kind: 'piece', folder: 'setups', name: run.setup, run: run.number }),
                },
              ]
            : []),
          { label: 'Remove', onClick: onRemove },
        ]}
        target={
          <IconButton size="row" title="Open, remove" label="Its actions">
            <MoreIcon />
          </IconButton>
        }
      />
    </div>
  );
}
