// The comparisons of the project at a glance (the home of Compare), in the
// pattern of the other homes: a comparison, the results of fits side by
// side (see CompareScreen): the datasets they fitted, how many results it
// compares, the best of them by the BIC, with what is wrong with it, if
// anything, and how far behind the next one is (of those that fitted one
// dataset alone, if it is the same: others' BICs do not compare), and when
// its file last changed. A click on the head of a column sorts by it, as
// the page remembers; each opens from its row.
import { useMemo } from 'react';
import {
  comparedRuns,
  datasetNames,
  onlyDataset,
  runTitle,
} from '@/entities/comparison/comparison';
import { useResultGlances } from '@/entities/fit/runs';
import { useProjectPath } from '@/entities/project/place';
import {
  BlockRow,
  BlockTable,
  NoValue,
  TimeCell,
  timeOf,
  useReportRow,
  type Column,
  type RowValues,
  type TableRow,
} from '@/features/blocks/BlockTable';
import { joinPath } from '@/features/data-files/FilePicker';
import { useBlockPath, useFittedRuns, usePiece, useProject } from '@/shared/api/queries';
import { grouped } from '@/shared/lib/format';
import { NumberCell } from '@/shared/ui/table/Table';
import { Warned } from './Warned';

const COLUMNS: Column[] = [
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
    <section className="screen">
      <BlockTable
        id="comparisons"
        columns={COLUMNS}
        names={info?.pieces.comparisons ?? []}
        none="No comparisons yet"
      >
        {(row) => (
          <ComparisonRow
            project={project}
            modified={info?.modified.comparisons?.[row.name] ?? null}
            {...row}
          />
        )}
      </BlockTable>
    </section>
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
  const piece = usePiece(useBlockPath(project, 'comparisons', name)).data;
  const runs = comparedRuns(piece);
  const known = useFittedRuns(project).data;
  const fitted = known ?? [];
  const found = runs.flatMap((run) => fitted.find((f) => f.run === joinPath(project, run)) ?? []);
  const datasets = datasetNames(found).join(', ');
  // (the results that fitted a dataset alone, if all of them the same)
  const alone = found.filter((run) => onlyDataset(run) !== null);
  const comparable = datasetNames(alone).length === 1 ? alone : [];
  const glances = useResultGlances(comparable.map((run) => run.run));
  const ranked = comparable
    .map((run, i) => ({
      title: runTitle(run.setup, run.number),
      bic: glances[i]?.bic ?? null,
      warnings: glances[i]?.warnings ?? [],
    }))
    .filter((r) => r.bic !== null)
    .sort((a, b) => a.bic! - b.bic!);
  const best = ranked[0] ?? null;
  const none = (
    <NoValue reading={piece === undefined || known === undefined || glances.includes(undefined)} />
  );
  const next = ranked.length > 1 ? ranked[1].bic! - ranked[0].bic! : null;
  const time = timeOf(modified);
  const row = useMemo<RowValues>(
    () => ({
      name,
      datasets,
      results: runs.length,
      best: best?.title ?? null,
      next,
      modified: time,
    }),
    [name, datasets, runs.length, best?.title, next, time],
  );
  useReportRow(name, row, onValues);
  return (
    <BlockRow project={project} folder="comparisons" name={name} focus={focus} problems={[]}>
      <td>{datasets || none}</td>
      <NumberCell>{runs.length}</NumberCell>
      <td>
        {best ? (
          <>
            {best.title} <Warned warnings={best.warnings} />
          </>
        ) : (
          none
        )}
      </td>
      <NumberCell>{next === null ? none : `+${grouped(next)}`}</NumberCell>
      <TimeCell time={modified} />
    </BlockRow>
  );
}
