// What a run is called, for people, alone and beside others, and in the names of files.
import type { AnyRun } from '@/shared/api/contract';

type Named = Pick<AnyRun, 'setup' | 'number'>;

/** A run among those of its fit (e.g. 'Run 2'). */
export const runLabel = ({ number }: Pick<AnyRun, 'number'>): string => `Run ${number}`;

/** The same within a sentence (e.g. 'run 2'). */
export const nameInSentence = (run: Pick<AnyRun, 'number'>) => runLabel(run).toLowerCase();

/** A run among those of all fits (e.g. 'disk, run 2'). */
export const runTitle = (run: Named): string => `${run.setup}, ${nameInSentence(run)}`;

/**
 * The same of runs beside each other, short: of one fit, their numbers (e.g. 'run 2'); of
 * several, without the words that all their names begin with (e.g. of lvhis014_kin and
 * lvhis014_light, 'kin, run 2').
 */
export function shortTitles(runs: Named[]): string[] {
  const names = [...new Set(runs.map(({ setup }) => setup))];
  if (names.length === 1 && runs.length > 1) return runs.map(nameInSentence);
  const [first, ...others] = names.map(wordsOf);
  let nsame = 0;
  while (
    others.length > 0 &&
    [first, ...others].every((words) => words.length > nsame + 1 && words[nsame] === first[nsame])
  )
    nsame += 1;
  return runs.map(({ setup, number }) =>
    runTitle({ setup: wordsOf(setup).slice(nsame).join(''), number }),
  );
}

/** The words of a name, each with what ends it (e.g. 'ngc_', 'kin'). */
const wordsOf = (name: string) => name.split(/(?<=[_/-])/);

/** A run in the names of files (e.g. 'disk-run2'). */
export const runFileName = ({ setup, number }: Named): string =>
  `${setup.replace(/\//g, '-')}-run${number}`;
