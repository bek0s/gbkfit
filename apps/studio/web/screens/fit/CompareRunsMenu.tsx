// What compares the runs of a fit (see RunsBar): a menu of a new
// comparison, of all of them or of the one shown, and of the comparisons
// of the project, which take that run in; each opens.
import { useCreateBlock, useFittedRuns, useReadBlocks, useUpdateBlock } from '../../api/queries';
import { comparedRuns, comparisonOf, datasetNames, runInProject, useComparisons } from '../../components/comparison';
import { joinPath } from '../../components/FilePicker';
import { CompareIcon } from '../../components/icons';
import { DropMenu, type MenuEntry } from '../../components/ui/overlays';
import { useStudio } from '../../studio';
import type { RunEntry } from './Runs';

export function CompareRunsMenu({ project, run, runs }: { project: string; run: RunEntry | null; runs: RunEntry[] }) {
  const { go } = useStudio();
  const create = useCreateBlock(project);
  const update = useUpdateBlock();
  const read = useReadBlocks(project);
  const comparisons = useComparisons(project);
  const fitted = useFittedRuns(project).data ?? [];
  const folderOf = (entry: RunEntry) => runInProject(project, entry.run!);
  // (how many results a comparison has, and of which datasets)
  const about = (compared: string[]) => {
    const datasets = datasetNames(fitted.filter((f) => compared.some((each) => f.run === joinPath(project, each))));
    return `${compared.length} ${compared.length === 1 ? 'result' : 'results'}${datasets.length ? ` of ${datasets.join(', ')}` : ''}`;
  };
  const make = (entries: RunEntry[]) => async () => {
    const name = freeName(runs[0].setup.replace(/\//g, '_'), comparisons.map((c) => c.name));
    await create.mutateAsync({ folder: 'comparisons', name, content: comparisonOf(entries.map(folderOf)) });
    go({ kind: 'block', folder: 'comparisons', name });
  };
  const entries: MenuEntry[] = [
    { section: 'New comparison' },
    ...(runs.length > 1 ? [{ label: `All ${runs.length} results of this fit`, onClick: make(runs) }] : []),
    ...(run ? [{ label: `Run ${run.number}`, onClick: make([run]) }] : runs.length === 1 ? [{ label: `Run ${runs[0].number}`, onClick: make(runs) }] : []),
    ...(run && comparisons.length
      ? [
          { section: `Add run ${run.number} to` },
          ...comparisons.map(({ name, runs: compared }) => ({
            label: name,
            description: compared.includes(folderOf(run)) ? 'It is in it' : about(compared),
            onClick: async () => {
              // (to its runs as they are now, which may have changed elsewhere)
              const [{ path, content }] = await read([{ folder: 'comparisons', name }]);
              const now = comparedRuns(content);
              if (!now.includes(folderOf(run))) await update.mutateAsync({ path, content: comparisonOf([...now, folderOf(run)]) });
              go({ kind: 'block', folder: 'comparisons', name });
            },
          })),
        ]
      : []),
  ];
  return (
    <DropMenu
      label="Compare runs"
      at="end"
      width={280}
      entries={entries}
      target={
        <button type="button" className="fit-run" title="Compare runs">
          <CompareIcon />
          <span className="fit-compare">Compare runs</span>
        </button>
      }
    />
  );
}

// A name not taken among names: the name, or with a number after it
function freeName(name: string, names: string[]): string {
  if (!names.includes(name)) return name;
  let n = 2;
  while (names.includes(`${name}_${n}`)) n += 1;
  return `${name}_${n}`;
}
