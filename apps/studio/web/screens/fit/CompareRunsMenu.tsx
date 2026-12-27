// What compares a run of a fit with others (on its page, see RunPage): a
// menu of the comparisons of the project, which take the run in, and a new
// comparison of it; either opens.
import { useCreateBlock, useFittedRuns, useReadBlocks, useUpdateBlock } from '../../api/queries';
import { joinPath } from '../../components/FilePicker';
import { Button } from '../../components/ui/basics';
import { DropMenu, type MenuEntry } from '../../components/ui/overlays';
import { useStudio } from '../../studio';
import { comparedRuns, comparisonOf, datasetNames, runInProject, useComparisons } from '../../components/comparison';

export function CompareRunsMenu({ project, run, setup }: { project: string; run: string; setup: string }) {
  const { go } = useStudio();
  const create = useCreateBlock(project);
  const update = useUpdateBlock();
  const read = useReadBlocks(project);
  const comparisons = useComparisons(project);
  const fitted = useFittedRuns(project).data ?? [];
  const relative = runInProject(project, run);
  // (how many results a comparison has, and of which datasets)
  const about = (runs: string[]) => {
    const datasets = datasetNames(fitted.filter((f) => runs.some((each) => f.run === joinPath(project, each))));
    return `${runs.length} ${runs.length === 1 ? 'result' : 'results'}${datasets.length ? ` of ${datasets.join(', ')}` : ''}`;
  };
  const entries: MenuEntry[] = [
    ...comparisons.map(({ name, runs }) => ({
      label: name,
      description: runs.includes(relative) ? 'it is in it' : `${about(runs)}: add it`,
      onClick: async () => {
        // (to its runs as they are now, which may have changed elsewhere)
        const [{ path, content }] = await read([{ folder: 'comparisons', name }]);
        const now = comparedRuns(content);
        if (!now.includes(relative)) await update.mutateAsync({ path, content: comparisonOf([...now, relative]) });
        go({ kind: 'block', folder: 'comparisons', name });
      },
    })),
    {
      label: 'A new comparison',
      description: 'with this run',
      onClick: async () => {
        const name = freeName(setup.replace(/\//g, '_'), comparisons.map((c) => c.name));
        await create.mutateAsync({ folder: 'comparisons', name, content: comparisonOf([relative]) });
        go({ kind: 'block', folder: 'comparisons', name });
      },
    },
  ];
  return <DropMenu label="Compare this run" at="end" entries={entries} target={<Button kind="small">Compare runs</Button>} />;
}

// A name not taken among names: the name, or with a number after it
function freeName(name: string, names: string[]): string {
  if (!names.includes(name)) return name;
  let n = 2;
  while (names.includes(`${name}_${n}`)) n += 1;
  return `${name}_${n}`;
}
