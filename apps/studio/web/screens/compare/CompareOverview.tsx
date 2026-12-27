// The comparisons of the project at a glance (the home of Compare), in the
// pattern of the other homes: a comparison, the results of fits side by
// side (see CompareScreen): the datasets they fitted, how many results it
// compares, the best of them by the BIC, with what is wrong with it, if
// anything, and how far behind the next one is (of those that fitted one
// dataset alone, if it is the same: others' BICs do not compare), and when
// its file last changed. A click on the head of a column sorts by it, as
// the page remembers; each opens from its row.
import { useMemo } from 'react';
import { useBlockPath, useFittedRuns, usePiece, useProject } from '../../api/queries';
import { joinPath } from '../../components/FilePicker';
import { grouped, when } from '../../components/format';
import { sortedKeys, TableHeading, useRowFocus, type RowFocus, type Sort } from '../../components/ui/table';
import { BlockRow, ColumnHeads, useReportRow, useRowValues, type Column, type RowValues } from '../../shell/BlockTable';
import { useRemembered } from '../../components/remember';
import { ScreenHead } from '../../shell/ScreenHead';
import { sectionNamed } from '../../shell/sections';
import { useStudio } from '../../studio';
import { useResultGlances } from '../fit/Runs';
import { Warned } from './Warned';
import { comparedRuns, datasetNames, onlyDataset, runTitle } from '../../components/comparison';

const COLUMNS: Column[] = [
  { key: 'name', title: 'Comparison', by: 'name' },
  { key: 'datasets', title: 'Datasets', by: 'its datasets' },
  { key: 'results', title: 'Results', by: 'the number of results', numeric: true },
  { key: 'best', title: 'Best', by: 'its best result, by the BIC' },
  { key: 'next', title: 'Next, ΔBIC', by: 'how far behind the next result is', numeric: true },
  { key: 'modified', title: 'Modified', by: 'when its file last changed', downFirst: true },
];

export function CompareOverview() {
  const { project, startAdding } = useStudio();
  const info = useProject(project).data;
  const names = info?.pieces.comparisons ?? [];
  const [sort, setSort] = useRemembered<Sort>('comparisons:sort', { column: 'name', down: false });
  const [values, report] = useRowValues();
  const sorted = sortedKeys(names, values, sort);
  const focusOf = useRowFocus(sorted);
  if (project === null) return null;
  return (
    <section className="screen ov-screen">
      <ScreenHead title={sectionNamed('compare').overview?.title ?? 'Compare'} />
      <div className="ov-scroll">
        <TableHeading title="Comparisons" count={names.length} addLabel="Add a comparison" onAdd={() => startAdding('comparisons')} />
        {names.length === 0 ? (
          <p className="ov-empty">The project has no comparison yet: the results of fits side by side.</p>
        ) : (
          <table className="ov-table">
            <ColumnHeads columns={COLUMNS} sort={sort} onSort={setSort} />
            <tbody>
              {sorted.map((name) => (
                <ComparisonRow key={name} project={project} name={name} modified={info?.modified.comparisons?.[name] ?? null} focus={focusOf(name)} onValues={report} />
              ))}
            </tbody>
          </table>
        )}
      </div>
    </section>
  );
}

function ComparisonRow({ project, name, modified, focus, onValues }: { project: string; name: string; modified: string | null; focus: RowFocus; onValues: (name: string, row: RowValues | null) => void }) {
  const piece = usePiece(useBlockPath(project, 'comparisons', name)).data;
  const runs = comparedRuns(piece);
  const fitted = useFittedRuns(project).data ?? [];
  const found = runs.flatMap((run) => fitted.find((f) => f.run === joinPath(project, run)) ?? []);
  const datasets = datasetNames(found).join(', ');
  // (the results that fitted a dataset alone, if all of them the same)
  const alone = found.filter((run) => onlyDataset(run) !== null);
  const comparable = datasetNames(alone).length === 1 ? alone : [];
  const glances = useResultGlances(comparable.map((run) => run.run));
  const ranked = comparable.map((run, i) => ({ title: runTitle(run.setup, run.number), bic: glances[i]?.bic ?? null, warnings: glances[i]?.warnings ?? [] })).filter((r) => r.bic !== null).sort((a, b) => a.bic! - b.bic!);
  const best = ranked[0] ?? null;
  const next = ranked.length > 1 ? ranked[1].bic! - ranked[0].bic! : null;
  const time = modified === null ? null : Date.parse(modified);
  const row = useMemo<RowValues>(() => ({ name, datasets, results: runs.length, best: best?.title ?? null, next, modified: time }), [name, datasets, runs.length, best?.title, next, time]);
  useReportRow(name, row, onValues);
  const dash = <span className="ov-faint">—</span>;
  return (
    <BlockRow project={project} folder="comparisons" name={name} focus={focus} problems={[]}>
      <td>{datasets || <span className="ov-faint">none yet</span>}</td>
      <td className="ov-num">{runs.length}</td>
      <td>
        {best ? (
          <>
            {best.title} <Warned warnings={best.warnings} />
          </>
        ) : runs.length === 1 ? (
          <span className="ov-faint">one result</span>
        ) : (
          dash
        )}
      </td>
      <td className="ov-num">{next === null ? dash : `+${grouped(next)}`}</td>
      <td className="ov-time">{modified === null ? dash : when(modified)}</td>
    </BlockRow>
  );
}
