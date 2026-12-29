// The problems of what the user gave, as the library finds them, and what
// a screen still needs: each with the path of the option that fixes it.
// How they show at their fields: ui/state/Problems.

export type Severity = 'error' | 'warning';

// A problem of the options of a piece, as the server reports it (see
// its Problem): an error or a warning, the path of the option that fixes
// it ([] if none), and its message
export interface Problem {
  severity: Severity;
  path: (string | number)[];
  message: string;
}

export type Path = Problem['path'];

// Whether problems have an error: of warnings alone, the piece is made
export function hasError(problems: readonly Pick<Problem, 'severity'>[]): boolean {
  return problems.some((problem) => problem.severity === 'error');
}

// A problem as people read it: without the place the library prefixes
// (e.g. '[pieces.0] ', or 'params.properties.' of a parameter) nor the
// names of the errors of Python (e.g. 'ValueError: ')
export function problemText(message: string): string {
  return message
    .replace(/^\[[^\]]*\] |^params\.properties\./, '')
    .replace(/\b[A-Za-z]+Error: /g, '');
}

export const startsWith = (path: Path, prefix: Path) =>
  prefix.length <= path.length && prefix.every((part, i) => part === path[i]);

// The home of a problem among the fields: that whose path, or the prefix
// it catches, starts the most of its path (the path, of the same length;
// null: none)
export function homeOf(path: Path, homes: readonly Pick<Place, 'path' | 'catches'>[]): Path | null {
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

// A part of what a screen is of (e.g. a field, or a galaxy of a fit): its
// path, its name in the list of the counter, and the prefix whose
// otherwise homeless problems it takes (if any)
export interface Place {
  path: Path;
  label: string;
  catches?: Path;
}

// Where a problem is, in the names of a screen: that of its field, and
// what it is in that field, if the field holds more (e.g. "The parameters
// › disk_incl", "The galaxy ngc › components #2 › rnodes")
export function placeText(path: Path, home: { path: Path; label: string } | null): string {
  const inside =
    home === null ? path : startsWith(path, home.path) ? path.slice(home.path.length) : [];
  const parts: string[] = home === null ? [] : [home.label];
  inside.forEach((part, i) => {
    // (a place in a list goes with the name of the list)
    if (typeof part === 'number') parts.push(`${i > 0 ? `${parts.pop()} ` : ''}#${part + 1}`);
    else if (part !== 'properties') parts.push(part);
  });
  return parts.join(' › ');
}
