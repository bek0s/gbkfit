// What compares a run of a fit with others (on its page, see RunPage): a
// menu, for each dataset the run fitted (a joint fit, several), of the
// comparisons of the project of that dataset, which take the run in, and
// a new comparison of it with the run; either opens.
import { useQueries } from '@tanstack/react-query';
import { api, data } from '../../api/client';
import { keys, useCreateBlock, useFileText, useProject, useRun, useUpdateBlock } from '../../api/queries';
import { joinPath } from '../../components/FilePicker';
import { Button } from '../../components/ui/basics';
import { DropMenu, type MenuEntry } from '../../components/ui/overlays';
import { useStudio } from '../../studio';
import { comparisonOf } from './comparison';

export function CompareRunsMenu({ project, run, setup }: { project: string; run: string; setup: string }) {
  const { go } = useStudio();
  const create = useCreateBlock(project);
  const update = useUpdateBlock();
  const manifest = useRun(run).data;
  const product = manifest?.products.find((p) => p.kind === 'setup');
  const sources = useFileText(product ? `${run}/${String(product.path)}` : null).data;
  // (the datasets it fitted, by name: of its sources, datasets/<name>.yaml or .json)
  const datasets = (() => {
    try {
      const listed = sources ? ((JSON.parse(sources) as { datasets?: (string | null)[] }).datasets ?? []) : [];
      return [...new Set(listed.flatMap((path) => (path && /^datasets\/(.+)\.(yaml|json)$/.exec(path)?.[1]) || []))];
    } catch {
      return [];
    }
  })();
  const names = useProject(project).data?.pieces.comparisons ?? [];
  const pieces = useQueries({
    queries: names.map((name) => {
      const path = joinPath(project, `comparisons/${name}.yaml`);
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
          if (!comparison.runs.includes(relative)) await update.mutateAsync({ path: joinPath(project, `comparisons/${name}.yaml`), content: { ...(pieces[names.indexOf(name)]?.data as Record<string, unknown>), runs: [...comparison.runs, relative] } });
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
