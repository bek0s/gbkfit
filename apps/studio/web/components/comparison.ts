// A comparison of the project, a piece of the Studio (comparisons/<name>):
// the results of fits of one dataset side by side. Its options: datasets,
// a list of the name of its dataset (a list, as the pieces of the Studio
// name others, which then follow their names; see the server's Workspace),
// and runs, the runs whose best fits it compares, by their folders
// relative to the project (e.g. 'runs/disk/2').
import { blockPath, usePieces, useProject } from '../api/queries';
import { isObject, type Options } from './schema';

export interface Comparison {
  dataset: string | null;
  runs: string[];
}

// The comparison of the options of a piece (none yet: nothing)
export function comparisonOf(options: unknown): Comparison {
  const value = isObject(options) ? options : {};
  const datasets = Array.isArray(value.datasets) ? value.datasets : [];
  const runs = Array.isArray(value.runs) ? value.runs : [];
  return { dataset: typeof datasets[0] === 'string' ? datasets[0] : null, runs: runs.filter((run): run is string => typeof run === 'string') };
}

// The comparisons of a project, by name (nothing in one not read yet)
export function useComparisons(project: string): { name: string; comparison: Comparison }[] {
  const info = useProject(project).data;
  const names = info?.pieces.comparisons ?? [];
  const pieces = usePieces(names.map((name) => blockPath(project, info, 'comparisons', name)));
  return names.map((name, i) => ({ name, comparison: comparisonOf(pieces[i]) }));
}

// The comparisons of a project that compare any of its runs (by their
// folders in the workspace), as blocks of it
export function useComparing(project: string, runs: string[]): { folder: string; name: string }[] {
  const named = runs.map((run) => runInProject(project, run));
  return useComparisons(project)
    .filter(({ comparison }) => comparison.runs.some((run) => named.includes(run)))
    .map(({ name }) => ({ folder: 'comparisons', name }));
}

// The options of a comparison of a dataset and runs, the others kept
export function withComparison(options: Options, comparison: Comparison): Options {
  return { ...options, datasets: comparison.dataset === null ? [] : [comparison.dataset], runs: comparison.runs };
}

// The folder of a run relative to its project, as comparisons name it
// (from that in the workspace)
export function runInProject(project: string, run: string): string {
  return project === '.' ? run : run.slice(project.length + 1);
}

// A run of a fit for people: its setup and its number (e.g. 'disk #2')
export function runTitle(setup: string, number: number): string {
  return `${setup} #${number}`;
}

// The colour of the result at an index of a comparison: one each, in the
// order of the categorical colours of the palette
export function resultColour(index: number): string {
  return `var(--cat${(index % 6) + 1})`;
}
