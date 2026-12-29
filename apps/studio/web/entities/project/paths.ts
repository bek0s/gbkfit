// The files that a project names by their paths in it, and the server by
// theirs in the workspace; one that is absolute, or in the home folder, has
// the same path in both.

// (a project that is the workspace itself is '.')
const prefixOf = (project: string) => (project === '.' ? '' : `${project}/`);

// The path in the workspace of a file of a project (or of a run, a folder)
export const inWorkspace = (path: string, project: string): string =>
  /^[/~]/.test(path) ? path : prefixOf(project) + path;

// The path in a project of a file of the workspace (of one that is not in the
// project, itself)
export function inProject(path: string, project: string): string {
  const prefix = prefixOf(project);
  return path.startsWith(prefix) ? path.slice(prefix.length) : path;
}
