// A comparison of the project, a piece of the Studio (comparisons/<name>):
// the results of fits side by side, of one dataset or of several. Its
// options: runs, the runs whose best fits it compares, by their folders
// relative to the project (e.g. 'runs/disk/2'). The data that each fitted
// are those of its run (see EndedRun).
import { usePiecesOf } from '@/entities/piece/queries';
import { inProject } from '@/entities/project/paths';
import { useProject } from '@/entities/project/queries';
import { isObject, type Options } from '@/shared/lib/options';

// The runs of the options of a comparison (none yet: nothing)
export function runsOfComparison(options: unknown): string[] {
  const runs = isObject(options) && Array.isArray(options.runs) ? options.runs : [];
  return runs.filter((run): run is string => typeof run === 'string');
}

// The options of a comparison of runs
export function comparisonOf(runs: string[]): Options {
  return { runs };
}

// The comparisons of a project, by name (runs null: not read yet, or they cannot be)
export function useComparisons(project: string): { name: string; runs: string[] | null }[] {
  const names = useProject(project).data?.names.comparisons ?? [];
  const pieceOf = usePiecesOf(project, 'comparisons');
  return names.map((name) => {
    const { content } = pieceOf(name);
    return { name, runs: content ? runsOfComparison(content) : null };
  });
}

// The comparisons of a project that compare any of its runs (by their
// folders in the workspace), by name
export function useComparing(project: string, runs: string[]): string[] {
  const named = runs.map((run) => inProject(run, project));
  return useComparisons(project)
    .filter((comparison) => comparison.runs?.some((run) => named.includes(run)))
    .map(({ name }) => name);
}

// The colour of the result at an index of a comparison, in the order of the
// six categorical colours of the palette; of the next six, a shade of each
// towards the text (of more results than these, some have the same one)
export function resultColour(index: number): string {
  const hue = `var(--cat${(index % 6) + 1})`;
  return index % 12 < 6 ? hue : `color-mix(in oklab, ${hue} 50%, var(--fg))`;
}
