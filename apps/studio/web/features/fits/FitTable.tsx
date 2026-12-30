// The table of the fits of a project. A row has the galaxies and the datasets of the fit, its
// fitter, the number of its runs with their lowest χ²ᵣ and BIC, its latest run, and the buttons
// that run the fit.
import { useInViewport } from '@mantine/hooks';
import { useMemo } from 'react';
import { useSharedChanges } from '@/entities/fit/changedSince';
import { SETUP_CHECKS } from '@/entities/fit/queries';
import { datasetOf } from '@/entities/fit/recipe/datasets';
import { IN_PLACE, itemLabel, itemsOf } from '@/entities/fit/recipe/items';
import { deviceRefusal } from '@/entities/library/devices';
import { useDefs, useDevices } from '@/entities/library/queries';
import { titleOf, type Defs } from '@/entities/library/schema';
import { useCheck } from '@/entities/piece/checks';
import type { ListedPiece } from '@/entities/piece/listed';
import { usePiecesOf } from '@/entities/piece/queries';
import { useProject } from '@/entities/project/queries';
import { useRunsOf } from '@/entities/run/queries';
import { meritsOf, type Merit, type Merits } from '@/entities/run/merits';
import { nameInSentence, runLabel } from '@/entities/run/names';
import {
  PieceLink,
  PieceRow,
  PieceTable,
  NoValue,
  timeOf,
  useReportRow,
  type TableColumn,
  type RowValues,
  type TableRow,
} from '@/features/pieces/PieceTable';
import type { AnyRun } from '@/shared/api/contract';
import { grouped, significant } from '@/shared/lib/format';
import { isObject } from '@/shared/lib/options';
import { failureOf, hasError } from '@/shared/lib/problems';
import { NumberCell } from '@/shared/ui/table/Table';
import { Cut } from '@/shared/ui/text/Cut';
import { LatestRunCell } from './LatestRunCell';
import { RunKeys } from './RunKeys';

const FIT_COLUMNS: TableColumn[] = [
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
  const pieceOf = usePiecesOf(project, 'setups');
  return (
    <PieceTable id="fits" columns={FIT_COLUMNS} names={fits} none="No fits yet">
      {(row) => (
        <FitRow
          project={project}
          piece={pieceOf(row.name)}
          defs={defs}
          fitters={info?.names.fitters ?? []}
          {...row}
        />
      )}
    </PieceTable>
  );
}

const NO_RUNS: AnyRun[] = [];

// A longer list of galaxies or datasets is cut (characters)
const LIST_CAP = 26;

function FitRow({
  project,
  name,
  piece: { content: setup, problems: unread },
  defs,
  fitters,
  focus,
  onValues,
}: {
  project: string;
  piece: ListedPiece;
  defs: Defs | undefined;
  // The names of the fitters of the project
  fitters: string[];
} & TableRow) {
  const { ref, inViewport } = useInViewport<HTMLTableRowElement>();
  const { check, error } = useCheck(SETUP_CHECKS, project, name, inViewport);
  const found = check?.problems ?? [];
  // The check of a fit that cannot be read has the same error as `unread`: only one of the two is
  // shown.
  const problems = [
    ...(hasError(found) ? found : [...unread, ...found]),
    ...(error ? [failureOf(error)] : []),
  ];
  const known = useRunsOf(project, name);
  const runs = known ?? NO_RUNS;
  const latest = runs.at(-1) ?? null;
  const merits = meritsOf(runs);
  const { reduced_chi2: chi2, bic } = merits.lowest;
  // The runs of a fit are compared, so they must have the same data and the same model.
  const shared = useSharedChanges(project, name, runs);
  const devices = useDevices().data;

  const options = setup ?? {};
  const galaxies = itemsOf(options, 'galaxies').map(itemLabel).join(', ');
  const data = itemsOf(options, 'observations')
    .map((_, i) => {
      const dataset = datasetOf(options, i);
      return typeof dataset === 'string' ? dataset : isObject(dataset) ? IN_PLACE : 'none';
    })
    .join(', ');
  const { fitter } = options;
  const fitterType =
    isObject(fitter) && typeof fitter.type === 'string'
      ? titleOf(defs, 'fitter', fitter.type)
      : null;
  const fitterSort = typeof fitter === 'string' ? fitter : fitterType;
  const created = latest !== null && 'created' in latest ? latest.created : null;
  const row = useMemo<RowValues>(
    () => ({
      name,
      galaxies,
      data,
      fitter: fitterSort,
      runs: runs.length,
      latest: timeOf(created),
      chi2: chi2?.value ?? null,
      bic: bic?.value ?? null,
    }),
    [name, galaxies, data, fitterSort, runs.length, created, chi2?.value, bic?.value],
  );
  useReportRow(name, row, onValues);
  // Why the fit cannot run; null if it can
  const refusal = hasError(problems)
    ? 'its errors first'
    : shared !== null && shared.changed.length > 0
      ? `its data or its model changed since ${shared.since}`
      : (check?.fit_problem ?? deviceRefusal(options, devices));
  const none = <NoValue reading={setup === undefined && !hasError(problems)} />;
  const areRunsRead = known !== undefined;
  return (
    <PieceRow
      ref={ref}
      project={project}
      folder="setups"
      name={name}
      focus={focus}
      problems={problems}
      actions={
        <RunKeys
          project={project}
          name={name}
          latest={latest}
          refusal={refusal}
          isChecked={check !== undefined}
        />
      }
    >
      <td>{galaxies ? <Cut max={LIST_CAP} title={galaxies} /> : none}</td>
      <td>{data ? <Cut max={LIST_CAP} title={data} /> : none}</td>
      <td>
        {typeof fitter === 'string' ? (
          <PieceLink folder="fitters" name={fitter} exists={fitters.includes(fitter)} />
        ) : (
          (fitterType ?? none)
        )}
      </td>
      <NumberCell>{runs.length}</NumberCell>
      <NumberCell>
        <LowestMerit
          of="reduced_chi2"
          {...merits}
          text={(value) => significant(value, 4)}
          isRead={areRunsRead}
        />
      </NumberCell>
      <NumberCell>
        <LowestMerit of="bic" {...merits} text={grouped} isRead={areRunsRead} />
      </NumberCell>
      <LatestRunCell project={project} name={name} latest={latest} isRead={areRunsRead} />
    </PieceRow>
  );
}

// The lowest χ²ᵣ or BIC of the runs of a fit. The tooltip names the run that has it, and gives the
// value of the latest run.
function LowestMerit({
  of,
  last,
  lowest,
  text,
  isRead,
}: Merits & { of: Merit; text: (value: number) => string; isRead: boolean }) {
  const least = lowest[of];
  if (least === null) return <NoValue reading={!isRead} />;
  const ofLast = last?.statistics[of] ?? null;
  const note =
    last === null || least.run === last || ofLast === null
      ? ''
      : `\nThe latest, ${nameInSentence(last)}: ${text(ofLast)}`;
  return <span title={`${runLabel(least.run)}${note}`}>{text(least.value)}</span>;
}
