// A comparison of the project, a piece of the Studio (comparisons/<name>):
// the results of fits of one dataset side by side. Its options: datasets,
// a list of the name of its dataset (a list, as the pieces of the Studio
// name others, which then follow their names; see the server's Workspace),
// and runs, the runs whose best fits it compares, by their folders
// relative to the project (e.g. 'runs/disk/2').
import { isObject } from '../../components/SchemaForm';
import type { Options } from '../galaxy/options';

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

// The options of a comparison of a dataset and runs, the others kept
export function withComparison(options: Options, comparison: Comparison): Options {
  return { ...options, datasets: comparison.dataset === null ? [] : [comparison.dataset], runs: comparison.runs };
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
