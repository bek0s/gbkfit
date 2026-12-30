// The comparisons of the project, i.e. the home of Compare. A comparison has the results of several
// fits side by side (see CompareScreen).
//
// A row has the datasets that the results fitted, the number of results, the best result by its BIC
// with its warnings, how far the next one is behind it, and when the file was last changed. The
// best is only given if all results fitted one and the same dataset, as BICs of other data do not
// compare.
//
// A click on the head of a column sorts by it, and the page remembers this. A click on a row opens
// the comparison.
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

// `modified` is when the file was last changed, in ISO 8601. Null if it is not known.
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
  // The best result, if the results can be compared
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
