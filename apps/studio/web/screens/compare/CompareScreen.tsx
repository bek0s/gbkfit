// The screen of a comparison (comparisons/<name>, see comparison.ts): the
// results of fits side by side. Its sheet: the datasets that its results
// fitted (a picture of each, and what it is; it opens), and the results,
// each the best fit of a run, in a colour of its own (that of its pictures
// and of its curves): its fit and number, its χ² reduced and how far its
// BIC is behind the best of those that fitted the same dataset alone (BICs
// of other data, e.g. of a joint fit, do not compare), its fitter, when it
// ran and how it ended, what hides it from the pictures, and its menu (its
// run, or out of the comparison); what adds one, from the runs of the
// project, by fit (those still running, or that failed, not yet). Its
// pictures: the results against their data (see CompareBoard). Its edits
// are written to its file when saved (also Ctrl+S).
import { useMemo, useState } from 'react';
import {
  comparedRuns,
  comparisonOf,
  datasetNames,
  datasetsOf,
  onlyDataset,
  resultColour,
  runFileName,
  runInProject,
  runTitle,
  shortTitles,
} from '@/entities/comparison/comparison';
import { useDefs } from '@/entities/library/queries';
import { isObject, titled, titleOf, type Defs } from '@/entities/library/schema';
import { usePiece } from '@/entities/piece/queries';
import { go, useProjectPath } from '@/entities/project/place';
import { blockPath, useProject } from '@/entities/project/queries';
import { useRuns } from '@/entities/run/queries';
import { hasResult, signOf } from '@/entities/run/states';
import { useBlockHead } from '@/features/blocks/BlockMenu';
import { ScreenHead } from '@/features/blocks/ScreenHead';
import { joinPath } from '@/features/data-files/FilePicker';
import { useEditedBlock } from '@/features/drafts/useEditedBlock';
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
import { Piece, PieceBlock, PieceHead } from '@/shared/ui/sheet/Piece';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { Empty } from '@/shared/ui/state/Empty';
import { Failure, Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { CompareBoard } from './CompareBoard';
import type { CompareResult } from './results';
import { Warned } from './Warned';

// A result of the comparison: its run, relative to the project, in its
// colour (fitted null: the project has no such run), and its result in a
// few numbers (null: none; undefined: not read yet)
interface Result {
  run: string;
  colour: string;
  fitted: AnyRun | null;
}

export function CompareScreen({ name }: { name: string }) {
  const project = useProjectPath();
  const edited = useEditedBlock(project, 'comparisons', name);
  const head = useBlockHead(project, 'comparisons', name);
  const defs = useDefs();
  const runs = comparedRuns(edited.options);
  const known = useRuns(project);
  // (the results hidden from the pictures, by run: of the screen, not saved)
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const results = runs.map((run, i): Result => ({
    run,
    colour: resultColour(i),
    fitted: known?.find((one) => one.run === joinPath(project, run)) ?? null,
  }));
  const found = results.flatMap((r) => (r.fitted ? [{ ...r, fitted: r.fitted }] : []));
  const datasets = datasetNames(found.map((r) => r.fitted));
  const short = shortTitles(found.map((r) => r.fitted));
  const shown = found.map(({ run, colour, fitted: f }, i): CompareResult => ({
    run: f.run,
    title: runTitle(f.setup, f.number),
    short: short[i],
    name: runFileName(f.setup, f.number),
    colour,
    datasets: datasetsOf(f),
    isHidden: hidden.has(run),
  }));
  // (at its line: that a run is gone, and what is wrong with a result)
  const isRead = known !== undefined;
  const resultsKey = JSON.stringify(results);
  const problems = useMemo(
    () =>
      results.flatMap(({ fitted: run }, i): Problem[] =>
        run === null
          ? isRead
            ? [{ severity: 'error', path: ['runs', i], message: 'The project has no such run' }]
            : []
          : (hasResult(run) ? run.warnings : []).map(({ message }) => ({
              severity: 'warning',
              path: ['runs', i],
              message,
            })),
      ),
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- as the results change, not their list
    [resultsKey, isRead],
  );
  return (
    <ProblemsProvider problems={problems}>
      <section className="screen">
        <ScreenHead title={head.title} saving={edited} menu={head.menu} />
        {edited.error && <Failure className="screen-error">{edited.error.message}</Failure>}
        {!edited.options || known === undefined ? (
          <Note className="screen-error">Reading the comparison…</Note>
        ) : (
          <SheetLayout
            sheet={
              <Sheet label="The comparison">
                <DatasetsBlock
                  project={project}
                  datasets={datasets}
                  pieces={edited.blocks.datasets ?? []}
                  runs={found.map((r) => r.fitted)}
                  defs={defs}
                />
                <ResultsBlock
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
      </section>
    </ProblemsProvider>
  );
}

// The datasets that the results fitted: a picture of each, what it is, and
// how many fitted it, if not all; each that is a piece of the project opens
function DatasetsBlock({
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
    <PieceBlock title="Datasets" empty={datasets.length === 0}>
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
    </PieceBlock>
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
  const info = useProject(project).data;
  const options = usePiece(isPiece ? blockPath(project, info, 'datasets', name) : null).data;
  const kind =
    isObject(options) && typeof options.type === 'string'
      ? titled(defs, 'dataset', options.type).label
      : null;
  const open = () => go({ kind: 'block', folder: 'datasets', name });
  return (
    <Piece>
      <PieceHead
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
    </Piece>
  );
}

// The results of the comparison, each in its colour (see the head of the
// module), and what adds one
function ResultsBlock({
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
  // Whether they are of several datasets
  several: boolean;
  // The runs of the project, which can be added
  known: AnyRun[];
  hidden: Set<string>;
  defs: Defs | undefined;
  onHide: (run: string) => void;
  onChange: (runs: string[]) => void;
}) {
  const runs = results.map((r) => r.run);
  // (the BICs that compare with that of a result: of those that fitted the
  // same dataset alone, its own among them; none of a joint fit)
  const peers = (run: AnyRun | null) => {
    const dataset = run && onlyDataset(run);
    return dataset === null
      ? []
      : results.flatMap(({ fitted: other }) =>
          other && onlyDataset(other) === dataset ? (bicOf(other) ?? []) : [],
        );
  };
  // (the runs that can be added, by fit: those with a result, the others greyed)
  const left = known
    .filter((run) => !runs.includes(runInProject(project, run.run)))
    .sort((a, b) => createdOf(b).localeCompare(createdOf(a)));
  const adds = [...new Set(left.map((run) => run.setup))].flatMap((setup) =>
    left
      .filter((run) => run.setup === setup)
      .map((run): MenuEntry => ({
        label: runTitle(setup, run.number),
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
        onClick: () => onChange([...runs, runInProject(project, run.run)]),
      })),
  );
  return (
    <PieceBlock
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
            peers={peers(result.fitted)}
            isHidden={hidden.has(result.run)}
            defs={defs}
            onHide={() => onHide(result.run)}
            onRemove={() => onChange(runs.filter((run) => run !== result.run))}
          />
        </ProblemField>
      ))}
    </PieceBlock>
  );
}

// When a run was made ('': it does not say)
const createdOf = (run: AnyRun) => ('created' in run ? run.created : '');

const bicOf = (run: AnyRun | null) => (run && hasResult(run) ? run.statistics.bic : null);

// (of a run that is gone, its folder)
function titleOfResult({ run, fitted }: Result): string {
  return fitted ? runTitle(fitted.setup, fitted.number) : run;
}

function ResultLine({
  result,
  several,
  peers,
  isHidden,
  defs,
  onHide,
  onRemove,
}: {
  result: Result;
  several: boolean;
  peers: number[];
  isHidden: boolean;
  defs: Defs | undefined;
  onHide: () => void;
  onRemove: () => void;
}) {
  const { fitted: run } = result;
  const fit = run && hasResult(run) ? run : null;
  const chi2 = fit?.statistics.reduced_chi2 ?? null;
  const bic = bicOf(run);
  const title = titleOfResult(result);
  const behind = bic === null || peers.length < 2 ? null : bic - Math.min(...peers);
  return (
    <div className="compare-result" data-hidden={isHidden || undefined}>
      <i className="compare-dot" style={{ background: result.colour }} aria-hidden="true" />
      <div className="compare-text">
        <b>{title}</b>
        {run && several && (
          <span>{datasetNames([run]).join(' + ') || 'Its data are not known'}</span>
        )}
        {run && !fit && (
          <span>No result{run.state !== 'complete' && `, ${signOf(run).word.toLowerCase()}`}</span>
        )}
        {fit && (
          <span
            title={
              behind === null
                ? undefined
                : `ΔBIC: of the results that fitted ${onlyDataset(fit)} alone`
            }
          >
            {chi2 !== null && `χ²ᵣ ${significant(chi2, 4)}, `}
            {behind !== null &&
              (Math.round(behind) === 0 ? 'best, ' : `ΔBIC +${grouped(behind)}, `)}
            {fit.warnings.length ? <Warned warnings={fit.warnings} /> : 'converged'}
          </span>
        )}
        {run === null ? (
          <span className="compare-gone">The project has no such run</span>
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
                    go({ kind: 'block', folder: 'setups', name: run.setup, run: run.number }),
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
