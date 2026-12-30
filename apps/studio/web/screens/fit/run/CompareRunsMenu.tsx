// The menu that compares the runs of a fit (see RunsBar). It makes a new comparison, of all runs or
// of the one that is shown, or adds that run to a comparison of the project. It then opens the
// comparison.
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { comparisonOf, runsOfComparison, useComparisons } from '@/entities/comparison/comparison';
import { datasetNames } from '@/entities/run/datasets';
import { pieceQuery, useUpdatePiece } from '@/entities/piece/queries';
import { inProject, inWorkspace } from '@/entities/project/paths';
import { go } from '@/entities/location/pageLocation';
import { useRuns } from '@/entities/run/queries';
import { useMake } from '@/features/pieces/NewPiece';
import type { AnyRun } from '@/shared/api/contract';
import { CompareIcon } from '@/shared/ui/icons/icons';
import { Menu } from '@/shared/ui/overlay/Menu';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import styles from './RunsBar.module.css';

export function CompareRunsMenu({
  project,
  run,
  runs,
}: {
  project: string;
  run: AnyRun | null;
  runs: AnyRun[];
}) {
  const make = useMake();
  const client = useQueryClient();
  const update = useUpdatePiece(project);
  const comparisons = useComparisons(project);
  const fitted = useRuns(project) ?? [];
  const folderOf = (entry: AnyRun) => inProject(entry.id, project);
  // How many results a comparison has, and of which datasets
  const about = (compared: string[] | null) => {
    if (compared === null) return undefined;
    const datasets = datasetNames(
      fitted.filter((f) => compared.some((each) => f.id === inWorkspace(each, project))),
    );
    return `${compared.length} ${compared.length === 1 ? 'result' : 'results'}${datasets.length ? ` of ${datasets.join(', ')}` : ''}`;
  };
  // Reads the comparison again before it adds the run, as its runs may have changed elsewhere
  const add = useMutation({
    mutationFn: async ({ name, folder }: { name: string; folder: string }) => {
      const query = pieceQuery(project, 'comparisons', name);
      const { content, revision } = await client.fetchQuery({ ...query, staleTime: 0 });
      const now = runsOfComparison(content);
      if (!now.includes(folder))
        await update.mutateAsync({
          folder: 'comparisons',
          name,
          content: comparisonOf([...now, folder]),
          basedOn: revision,
        });
      go({ kind: 'piece', folder: 'comparisons', name });
    },
  });
  const compare = (entries: AnyRun[]) => () =>
    make('comparisons', comparisonOf(entries.map(folderOf)), runs[0].setup);
  const entries: MenuEntry[] = [
    { section: 'New comparison' },
    ...(runs.length > 1
      ? [{ label: `All ${runs.length} results of this fit`, onClick: compare(runs) }]
      : []),
    ...(run
      ? [{ label: `Run ${run.number}`, onClick: compare([run]) }]
      : runs.length === 1
        ? [{ label: `Run ${runs[0].number}`, onClick: compare(runs) }]
        : []),
    ...(run && comparisons.length
      ? [
          { section: `Add run ${run.number} to` },
          ...comparisons.map(({ name, runs: compared }) => ({
            label: name,
            description: compared?.includes(folderOf(run)) ? 'It is in it' : about(compared),
            onClick: () => add.mutate({ name, folder: folderOf(run) }),
          })),
        ]
      : []),
  ];
  return (
    <Menu
      label="Compare runs"
      side="end"
      width={280}
      entries={entries}
      target={
        <button
          type="button"
          className={styles.run}
          title={add.error ? `Not added: ${add.error.message}` : 'Compare runs'}
          data-bad={add.error !== null || undefined}
        >
          <CompareIcon />
          <span>Compare runs</span>
        </button>
      }
    />
  );
}
