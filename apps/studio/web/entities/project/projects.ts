// The projects of the workspace, as the page names them.
import { workspace } from '@/shared/api/workspace';

// The name of a project for people: its folder in the workspace, or that of
// the workspace, if it is itself the project ('.')
export function projectName(path: string): string {
  return path === '.' ? workspace().name : path;
}
