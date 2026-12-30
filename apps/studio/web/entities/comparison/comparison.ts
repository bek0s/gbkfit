// A comparison shows the results of several fits side by side. It is a piece of the project
// (comparisons/<name>). Its option `runs` lists the compared runs by their folders within the
// project, e.g. 'runs/disk/2'. The data of each run are found through the run itself (see
// EndedRun).
import { usePiecesOf } from '@/entities/piece/queries';
import { inProject } from '@/entities/project/paths';
import { useProject } from '@/entities/project/queries';
import { isObject, type Options } from '@/shared/lib/options';

// The runs that a comparison compares; none if its options have no valid list
export function runsOfComparison(options: unknown): string[] {
  const runs = isObject(options) && Array.isArray(options.runs) ? options.runs : [];
  return runs.filter((run): run is string => typeof run === 'string');
}

// The options of a comparison of some runs
export function comparisonOf(runs: string[]): Options {
  return { runs };
}

// The comparisons of a project. `runs` is null while the comparison is not read yet, and if it
// cannot be read.
export function useComparisons(project: string): { name: string; runs: string[] | null }[] {
  const names = useProject(project).data?.names.comparisons ?? [];
  const pieceOf = usePiecesOf(project, 'comparisons');
  return names.map((name) => {
    const { content } = pieceOf(name);
    return { name, runs: content ? runsOfComparison(content) : null };
  });
}

// The names of the comparisons that include any of some runs. The runs are given by their folders
// in the workspace.
export function useComparing(project: string, runs: string[]): string[] {
  const named = runs.map((run) => inProject(run, project));
  return useComparisons(project)
    .filter((comparison) => comparison.runs?.some((run) => named.includes(run)))
    .map(({ name }) => name);
}

// The colour of a result by its index in the comparison. The first six results get the six category
// colours of the palette. The next six get a shade of the same colours, closer to the colour of the
// text. After twelve results the colours repeat.
export function resultColour(index: number): string {
  const hue = `var(--cat${(index % 6) + 1})`;
  return index % 12 < 6 ? hue : `color-mix(in oklab, ${hue} 50%, var(--fg))`;
}
