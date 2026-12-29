// A comparison of the project, a piece of the Studio (comparisons/<name>):
// the results of fits side by side, of one dataset or of several. Its
// options: runs, the runs whose best fits it compares, by their folders
// relative to the project (e.g. 'runs/disk/2'). The data that each fitted
// are those of its run (see the server's /fitted).
import { isObject, type Options } from '@/entities/library/schema';
import { blockPath, usePieces, useProject, type useFittedRuns } from '@/shared/api/queries';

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

// A run of a fit for people: its setup and its number (e.g. 'disk, run 2')
export function runTitle(setup: string, number: number): string {
  return `${setup}, run ${number}`;
}

// The same of runs beside each other, short: of one fit, their numbers
// (e.g. 'run 2'); of several, without the words that all their names begin
// with (e.g. of lvhis014_kin and lvhis014_light, 'kin, run 2')
export function shortTitles(runs: { setup: string; number: number }[]): string[] {
  const names = [...new Set(runs.map((run) => run.setup))];
  if (names.length === 1 && runs.length > 1) return runs.map((run) => `run ${run.number}`);
  const words = names.map((name) => name.split(/(?<=[_/-])/));
  let same = 0;
  while (
    words.length > 1 &&
    words.every((each) => each.length > same + 1 && each[same] === words[0][same])
  )
    same += 1;
  return runs.map((run) =>
    runTitle(
      run.setup
        .split(/(?<=[_/-])/)
        .slice(same)
        .join(''),
      run.number,
    ),
  );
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
  return run.datasets.map(({ observation, name }) => ({
    observation,
    name: name ?? `the data of ${run.setup}`,
  }));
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

// The colour of the result at an index of a comparison, in the order of the
// six categorical colours of the palette; of the next six, a shade of each
// towards the text (of more results than these, some have the same one)
export function resultColour(index: number): string {
  const hue = `var(--cat${(index % 6) + 1})`;
  return index % 12 < 6 ? hue : `color-mix(in oklab, ${hue} 50%, var(--fg))`;
}
