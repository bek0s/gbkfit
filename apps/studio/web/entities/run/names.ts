// The names of a run on its own, beside other runs, and in the names of files.
import type { AnyRun } from '@/shared/api/contract';

type Named = Pick<AnyRun, 'setup' | 'number'>;

/** The name of a run within its fit, e.g. 'Run 2'. */
export const runLabel = ({ number }: Pick<AnyRun, 'number'>): string => `Run ${number}`;

/** The name within a sentence, e.g. 'run 2'. */
export const nameInSentence = (run: Pick<AnyRun, 'number'>) => runLabel(run).toLowerCase();

/** The name of a run with its fit, e.g. 'disk, run 2'. */
export const runTitle = (run: Named): string => `${run.setup}, ${nameInSentence(run)}`;

/**
 * Short names of several runs. Runs of one fit only have their number, e.g. 'run 2'. For several
 * fits the words are left out with which all names begin, e.g. 'kin, run 2' for a run of
 * lvhis014_kin beside one of lvhis014_light.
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

/** The words of a name with their separators, e.g. 'ngc_' and 'kin'. */
const wordsOf = (name: string) => name.split(/(?<=[_/-])/);

/** The name of a run in the name of a file, e.g. 'disk-run2'. */
export const runFileName = ({ setup, number }: Named): string =>
  `${setup.replace(/\//g, '-')}-run${number}`;
