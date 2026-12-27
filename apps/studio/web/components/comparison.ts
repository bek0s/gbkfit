// A comparison of the project, a piece of the Studio (comparisons/<name>):
// the results of fits side by side, of one dataset or of several. Its
// options: runs, the runs whose best fits it compares, by their folders
// relative to the project (e.g. 'runs/disk/2'). The data that each fitted
// are those of its run (see the server's /fitted).
import { blockPath, useFittedRuns, usePieces, useProject } from '../api/queries';
import { isObject, type Options } from './schema';

// The runs of the options of a comparison (none yet: nothing)
export function comparedRuns(options: unknown): string[] {
  const runs = isObject(options) && Array.isArray(options.runs) ? options.runs : [];
  return runs.filter((run): run is string => typeof run === 'string');
}

// The options of a comparison of runs
export function comparisonOf(runs: string[]): Options {
  return { runs };
}

// The comparisons of a project, by name (nothing in one not read yet)
export function useComparisons(project: string): { name: string; runs: string[] }[] {
  const info = useProject(project).data;
  const names = info?.pieces.comparisons ?? [];
  const pieces = usePieces(names.map((name) => blockPath(project, info, 'comparisons', name)));
  return names.map((name, i) => ({ name, runs: comparedRuns(pieces[i]) }));
}

// The comparisons of a project that compare any of its runs (by their
// folders in the workspace), as blocks of it
export function useComparing(project: string, runs: string[]): { folder: string; name: string }[] {
  const named = runs.map((run) => runInProject(project, run));
  return useComparisons(project)
    .filter((comparison) => comparison.runs.some((run) => named.includes(run)))
    .map(({ name }) => ({ folder: 'comparisons', name }));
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

// A run of a fit in the names of files (e.g. 'disk-run2')
export function runFileName(setup: string, number: number): string {
  return `${setup.replace(/\//g, '-')}-run${number}`;
}

// A run of a fit of a project, as the server says it (see /fitted)
export type FittedRun = NonNullable<ReturnType<typeof useFittedRuns>['data']>[number];

// The datasets that a run fitted, by name (one in place, in its setup, by
// that of the setup), each with the index of its observation
export function datasetsOf(run: FittedRun): { observation: number; name: string }[] {
  return run.datasets.map(({ observation, name }) => ({ observation, name: name ?? `the data of ${run.setup}` }));
}

// The dataset that a run fitted alone (null: a joint fit of several): the
// χ² and the BIC of two runs compare if it is the same
export function onlyDataset(run: FittedRun): string | null {
  return run.datasets.length === 1 ? datasetsOf(run)[0].name : null;
}

// The names of the datasets that runs fitted, once each
export function datasetNames(runs: FittedRun[]): string[] {
  return [...new Set(runs.flatMap((run) => datasetsOf(run).map(({ name }) => name)))];
}

// The colour of the result at an index of a comparison: one each, in the
// order of the categorical colours of the palette
export function resultColour(index: number): string {
  return `var(--cat${(index % 6) + 1})`;
}
