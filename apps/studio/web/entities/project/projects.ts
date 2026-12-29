// The projects of the workspace, as the page lists and names them.
import { workspace } from '@/shared/api/workspace';

// How many of what was opened last a list shows (the search has them all)
export const RECENT = 5;

// The name of a project for people: its folder in the workspace, or that of
// the workspace, if it is itself the project ('.')
export function projectName(path: string): string {
  return path === '.' ? workspace().name : path;
}
