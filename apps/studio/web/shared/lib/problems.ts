// The problems of a piece: what the library finds wrong with its options, and what a screen still
// needs from the user. Each problem has the path of the option that fixes it.
// ui/state/ProblemsProvider shows the problems at their fields.

import { startsWith, type Path } from './options';

export type Severity = 'error' | 'warning';

// A problem in the options of a piece, as the server reports it (its shape Problem). The path is
// empty if no single option fixes the problem.
export interface Problem {
  severity: Severity;
  path: Path;
  message: string;
}

// The problem that stands for a failure of the server to describe a piece. No option fixes the
// failure, so the path is empty.
export const failureOf = ({ message }: Error): Problem => ({
  severity: 'error',
  path: [],
  message,
});

// Whether there is an error among the problems. The library still builds a piece that has only
// warnings.
export function hasError(problems: readonly Pick<Problem, 'severity'>[]): boolean {
  return problems.some((problem) => problem.severity === 'error');
}

// The path of the field that shows a problem; null if no field does. The field whose path matches
// the longest beginning of the problem's path is chosen. A field can also catch the problems of
// another path, and then that path counts for the field too.
export function homeOf(
  path: Path,
  homes: readonly Pick<ProblemPlace, 'path' | 'catches'>[],
): Path | null {
  let best: Path | null = null;
  let length = -1;
  for (const home of homes)
    if (startsWith(path, home.path) && home.path.length > length)
      [best, length] = [home.path, home.path.length];
  for (const home of homes)
    if (home.catches && startsWith(path, home.catches) && home.catches.length > length)
      [best, length] = [home.path, home.catches.length];
  return best;
}

// A place on a screen that can show problems, e.g. a field, or a galaxy of a fit. `label` is the
// name of the place in the list of all problems. `catches` is a path whose problems show here if
// they have no place of their own.
export interface ProblemPlace {
  path: Path;
  label: string;
  catches?: Path;
}

// Where a problem is, in the words of the screen: the name of the field, then the rest of the path
// if the field holds several options. Examples are "The parameters › disk_incl" and "The galaxy ngc
// › components #2 › rnodes".
export function placeText(path: Path, home: { path: Path; label: string } | null): string {
  const inside =
    home === null ? path : startsWith(path, home.path) ? path.slice(home.path.length) : [];
  const parts: string[] = home === null ? [] : [home.label];
  inside.forEach((part, i) => {
    // An index joins the name of its list, as in "components #2"
    if (typeof part === 'number') parts.push(`${i > 0 ? `${parts.pop()} ` : ''}#${part + 1}`);
    else if (part !== 'properties') parts.push(part);
  });
  return parts.join(' › ');
}
