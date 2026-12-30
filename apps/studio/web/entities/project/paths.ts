// Paths of files. A project names a file by the path in the project, and the server by the path in
// the workspace. An absolute path, or one in the home folder, is the same in both.

// The path '.' means that the workspace itself is the project
const prefixOf = (project: string) => (project === '.' ? '' : `${project}/`);

// The path in the workspace of a file or a folder of a project
export const inWorkspace = (path: string, project: string): string =>
  /^[/~]/.test(path) ? path : prefixOf(project) + path;

// The path in a project of a file of the workspace. A file outside the project keeps its path.
export function inProject(path: string, project: string): string {
  const prefix = prefixOf(project);
  return path.startsWith(prefix) ? path.slice(prefix.length) : path;
}
