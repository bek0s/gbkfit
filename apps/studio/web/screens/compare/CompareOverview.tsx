// The comparisons of the project at a glance (the home of Compare), in the
// pattern of the other homes: a comparison, the results of fits side by
// side (see CompareScreen): the datasets they fitted, how many results it
// compares, the best of them by the BIC, with what is wrong with it, if
// anything, and how far behind the next one is (of those that fitted one
// dataset alone, if it is the same: others' BICs do not compare), and when
// its file last changed. A click on the head of a column sorts by it, as
// the page remembers; each opens from its row.
import { useMemo } from 'react';
import { runsOfComparison } from '@/entities/comparison/comparison';
import { datasetNames } from '@/entities/run/datasets';
import { runTitle } from '@/entities/run/names';
import { useProjectPath } from '@/entities/location/pageLocation';
import { usePiece } from '@/entities/piece/queries';
import { inWorkspace } from '@/entities/project/paths';
import { useProject } from '@/entities/project/queries';
import { rankedByBic } from '@/entities/run/merits';
import { useRuns } from '@/entities/run/queries';
import { warningsOfFit } from '@/entities/run/states';
import {
  PieceRow,
  PieceTable,
  NoValue,
  rowProblems,
  TimeCell,
  timeOf,
  useReportRow,
  type TableColumn,
  type RowValues,
  type TableRow,
} from '@/features/pieces/PieceTable';
import { grouped } from '@/shared/lib/format';
import { NumberCell } from '@/shared/ui/table/Table';
import { ScreenFrame } from '@/shared/ui/view/ScreenFrame';
import { Warned } from './Warned';

const COLUMNS: TableColumn[] = [
  { key: 'name', title: 'Comparison', by: 'name' },
  { key: 'datasets', title: 'Datasets', by: 'its datasets' },
  { key: 'results', title: 'Results', by: 'the number of results', numeric: true },
  { key: 'best', title: 'Best', by: 'its best result, by the BIC' },
  { key: 'next', title: 'Next, ΔBIC', by: 'how far behind the next result is', numeric: true },
  { key: 'modified', title: 'Modified', by: 'when its file last changed', downFirst: true },
];

export function CompareOverview() {
  const project = useProjectPath();
  const info = useProject(project).data;
  return (
    <ScreenFrame>
      <PieceTable
        id="comparisons"
        columns={COLUMNS}
        names={info?.names.comparisons ?? []}
        none="No comparisons yet"
      >
        {(row) => (
          <ComparisonRow
            project={project}
            modified={info?.pieceOf('comparisons', row.name)?.modified ?? null}
            {...row}
          />
        )}
      </PieceTable>
    </ScreenFrame>
  );
}

// (modified: when its file last changed, ISO 8601; null: not known)
function ComparisonRow({
  project,
  name,
  modified,
  focus,
  onValues,
}: { project: string; modified: string | null } & TableRow) {
  const piece = usePiece(project, 'comparisons', name);
  const runs = runsOfComparison(piece.data?.content);
  const known = useRuns(project);
  const found = runs.flatMap(
    (run) => known?.find((one) => one.id === inWorkspace(run, project)) ?? [],
  );
  const datasets = datasetNames(found).join(', ');
  // (the best, if its results can be compared)
  const [first, second] = rankedByBic(found);
  const best = first ? runTitle(first.run) : null;
  const next = second ? second.bic - first.bic : null;
  const none = <NoValue reading={piece.isPending || known === undefined} />;
  const time = timeOf(modified);
  const row = useMemo<RowValues>(
    () => ({
      name,
      datasets,
      results: runs.length,
      best,
      next,
      modified: time,
    }),
    [name, datasets, runs.length, best, next, time],
  );
  useReportRow(name, row, onValues);
  return (
    <PieceRow
      project={project}
      folder="comparisons"
      name={name}
      focus={focus}
      problems={rowProblems(piece)}
    >
      <td>{datasets || none}</td>
      <NumberCell>{runs.length}</NumberCell>
      <td>
        {best ? (
          <>
            {best} <Warned warnings={warningsOfFit(first.run)} />
          </>
        ) : (
          none
        )}
      </td>
      <NumberCell>{next === null ? none : `+${grouped(next)}`}</NumberCell>
      <TimeCell time={modified} />
    </PieceRow>
  );
}
