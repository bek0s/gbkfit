// What compares a run of a fit with others (on its page, see RunPage): a
// menu, for each dataset the run fitted (a joint fit, several), of the
// comparisons of the project of that dataset, which take the run in, and
// a new comparison of it with the run; either opens.
import { useQueries } from '@tanstack/react-query';
import { api, data } from '../../api/client';
import { blockPath, keys, useCreateBlock, useProject, useReadBlocks, useRun, useUpdateBlock } from '../../api/queries';
import { Button } from '../../components/ui/basics';
import { DropMenu, type MenuEntry } from '../../components/ui/overlays';
import { useStudio } from '../../studio';
import { comparisonOf } from '../../components/comparison';

export function CompareRunsMenu({ project, run, setup }: { project: string; run: string; setup: string }) {
  const { go } = useStudio();
  const create = useCreateBlock(project);
  const update = useUpdateBlock();
  const read = useReadBlocks(project);
  // (the datasets it fitted, by name)
  const datasets = [...new Set((useRun(run).data?.datasets ?? []).filter((name) => name !== null))];
  const info = useProject(project).data;
  const names = info?.pieces.comparisons ?? [];
  const pieces = useQueries({
    queries: names.map((name) => {
      const path = blockPath(project, info, 'comparisons', name);
      return { queryKey: keys.piece(path), queryFn: () => data(api.GET('/api/v1/pieces/{path}', { params: { path: { path } } })) };
    }),
  });
  const relative = run.slice(project.length + 1);
  const entries: MenuEntry[] = datasets.flatMap((dataset) => {
    const of = names.map((name, i) => ({ name, comparison: comparisonOf(pieces[i]?.data) })).filter((c) => c.comparison.dataset === dataset);
    return [
      ...(datasets.length > 1 ? [{ section: dataset } as MenuEntry] : []),
      ...of.map(({ name, comparison }) => ({
        label: name,
        description: comparison.runs.includes(relative) ? 'it is in it' : `${comparison.runs.length} results: add it`,
        onClick: async () => {
          // (to its runs as they are now, which may have changed elsewhere)
          const [{ path, content }] = await read([{ folder: 'comparisons', name }]);
          const { runs } = comparisonOf(content);
          if (!runs.includes(relative)) await update.mutateAsync({ path, content: { ...content, runs: [...runs, relative] } });
          go({ kind: 'block', folder: 'comparisons', name });
        },
      })),
      {
        label: `A new comparison of ${dataset}`,
        description: 'with this run',
        onClick: async () => {
          const name = freeName(setup.replace(/\//g, '_'), names);
          await create.mutateAsync({ folder: 'comparisons', name, content: { datasets: [dataset], runs: [relative] } });
          go({ kind: 'block', folder: 'comparisons', name });
        },
      },
    ];
  });
  if (!datasets.length) return null;
  return <DropMenu label="Compare this run" at="end" entries={entries} target={<Button kind="small">Compare runs</Button>} />;
}

// A name not taken among names: the name, or with a number after it
function freeName(name: string, names: string[]): string {
  if (!names.includes(name)) return name;
  let n = 2;
  while (names.includes(`${name}_${n}`)) n += 1;
  return `${name}_${n}`;
}
