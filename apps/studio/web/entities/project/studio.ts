// The state of the Studio that its parts share: the open project, the
// screen on the stage, the projects and the blocks opened last, where each
// section was left. What keeps it is app/StudioProvider.
import { createContext, useContext } from 'react';
import type { Opened } from './memory';
import type { Screen } from './navigation';
import type { SectionKey } from './sections';

export interface Studio {
  // The path of the open project in the workspace (null: none)
  project: string | null;
  openProject: (path: string | null) => void;
  // The project asked for that the workspace does not have (null: none)
  missing: string | null;
  // The projects opened last, the latest first
  recent: Opened<{ path: string }>[];
  screen: Screen;
  // The key of the screen shown: another as another screen is shown; the
  // same as its block is renamed on it, so that the screen stays, with
  // its edits not saved
  screenKey: number;
  go: (screen: Screen) => void;
  // Show a run of the fit on the screen, by its number (null: the next
  // one): the same screen, with its edits; at an address of its own, or at
  // that of the run shown before (replace)
  showRun: (run: number | null, replace?: boolean) => void;
  // The blocks of the open project opened last, the latest first
  visited: Opened<{ screen: Screen }>[];
  // Take a project, or a block of the open one, off those opened last
  forgetProject: (path: string) => void;
  forgetVisit: (screen: Screen) => void;
  // Where each section of the open project was left: its screen shown
  // last (a block of it, or its overview), by section
  places: Partial<Record<SectionKey, Screen>>;
  // What is made (e.g. a new block) and then shown, once the user leaves the
  // screen, or at once if it takes the edits of the screen with it (if it
  // cannot be made, the screen stays)
  goToNew: (make: () => Promise<Screen>, takesEdits?: boolean) => void;
  // The block just made, whose name its screen opens to be typed (null:
  // none)
  unnamed: { folder: string; name: string } | null;
  setUnnamed: (block: { folder: string; name: string } | null) => void;
  // Whether there is a screen before and after this one, as the browser's
  // Back and Forward go to
  canGoBack: boolean;
  canGoForward: boolean;
  // What the page remembers of a project or a block follows it as it is
  // renamed (to: its new path or name) or deleted (to: null)
  movedProject: (path: string, to: string | null) => void;
  movedBlock: (folder: string, name: string, to: string | null) => void;
  // The name that a block no longer among those of its folder (names) has
  // now, if it was renamed (null: it was not, or is gone)
  renamedTo: (folder: string, name: string, names: string[]) => string | null;
  // Open the screen again, without its edits
  reopen: () => void;
}

export const StudioContext = createContext<Studio | null>(null);

export function useStudio(): Studio {
  const studio = useContext(StudioContext);
  if (studio === null) throw new Error('useStudio is used out of a StudioProvider');
  return studio;
}
