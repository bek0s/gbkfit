// The names of the projects of the workspace.
import { workspace } from '@/shared/api/workspace';

// The name of a project for the user: the path of its folder in the workspace. If the workspace
// itself is the project ('.'), it is the name of the workspace.
export function projectName(path: string): string {
  return path === '.' ? workspace().name : path;
}
