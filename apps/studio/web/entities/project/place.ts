// Where the user is: the open project and the screen on the stage. The
// address of the page says it (see navigation.ts) and leads to it; what goes
// elsewhere is here, for any part of the page. A screen with edits not saved
// is left once the user says so.
import { workspace } from '@/shared/api/workspace';
import { arrivedAt, pushEntry, replaceEntry, startEntries } from '@/shared/lib/entries';
import { createQuestion } from '@/shared/lib/question';
import { createStore, useStore } from '@/shared/lib/store';
import { forgetUnsaved, hasUnsaved } from '@/shared/lib/unsaved';
import { forgetRefused, refusedNow } from '@/shared/ui/field/refused';
import { isBlockFolder, type Block } from './blockKinds';
import {
  projectNow,
  screenMoved,
  withBlockMoved,
  withProjectMoved,
  withProjectsOf,
  withShown,
} from './memory';
import { changeMemory, memoryNow, recallMemory } from './memoryStore';
import { address, parseAddress, sameScreen, type Screen } from './navigation';
import type { SectionKey } from './sections';

interface Place {
  // The path of the open project in the workspace (null: none)
  project: string | null;
  screen: Screen;
  // Another for each screen opened, which is made anew; the same as its
  // block is renamed on it, or as it shows another run: the screen then
  // stays, with its edits
  visit: number;
  // Whether the block was just made: its screen opens with its name to be
  // typed
  isNew: boolean;
  // The project asked for that the workspace does not have (null: none)
  missing: string | null;
  // Whether the project is only that open last, as the page started: it is
  // not missed
  isRecalled: boolean;
}

const HOME: Screen = { kind: 'home' };

const place = createStore<Place>({
  project: null,
  screen: HOME,
  visit: 0,
  isNew: false,
  missing: null,
  isRecalled: false,
});

export const usePlace = () => useStore(place);
export const placeNow = () => place.get();

// The open project, for what is shown only while there is one
export function useProjectPath(): string {
  const { project } = usePlace();
  if (project === null) throw new Error('No project is open');
  return project;
}

// Start where the address says, or in the project open last, once the
// workspace is known (see api/workspace.ts)
export function startPlace(): void {
  recallMemory();
  startEntries();
  const { project, screen } = asked();
  const recalled = memoryNow().project;
  // (none is open before it)
  changeMemory((memory) => ({ ...memory, project: null }));
  move({ project: project ?? recalled, screen, isRecalled: project === null });
  window.addEventListener('popstate', arrive);
}

// What the address asks for: of a workspace that is itself a project ('.'),
// always that one, and of another never (e.g. the server was started inside
// a project before)
function asked(): { project: string | null; screen: Screen } {
  const { project, screen } = parseAddress(window.location.hash);
  if (workspace().is_project) return { project: '.', screen };
  return { project: project === '.' ? null : project, screen };
}

// Be elsewhere: the address says it (at an entry of its own of the history
// of the browser, if it is another), and it is remembered
function move(changes: Partial<Place>, isEntry = false): void {
  const next = { ...place.get(), ...changes };
  const to = address(next.project, next.screen);
  if (to !== window.location.hash) (isEntry ? pushEntry : replaceEntry)(to);
  changeMemory((memory) => withShown(memory, next, new Date().toISOString()));
  place.set(next);
}

// (a screen made anew: what the last one had is gone)
const anew = (project: string | null, screen: Screen): Partial<Place> => ({
  project,
  screen,
  visit: place.get().visit + 1,
  isNew: false,
  missing: null,
  isRecalled: false,
});

function forgetEdits(): void {
  forgetUnsaved();
  forgetRefused();
}

function open(project: string | null, screen: Screen, isNew = false): void {
  forgetEdits();
  move({ ...anew(project, screen), isNew }, true);
}

// Whether to leave a screen without its edits (see drafts/DraftQuestions)
export const leaving = createQuestion<null, true>();

// Do what leaves the screen: at once, or, if it loses edits not saved or
// numbers that no field can take, once the user says to leave them
// (takesEdits: it takes the edits with it)
export function leaveThen(leave: () => void, takesEdits = false): void {
  if (refusedNow().length === 0 && (takesEdits || !hasUnsaved())) leave();
  else void leaving.ask(null).then((leaves) => leaves && leave());
}

// The browser went back or forth, or to an address typed. The screen of
// another run stays; of another screen, the browser is taken back to this
// one until the user leaves it
function arrive(): void {
  const steps = arrivedAt();
  const now = place.get();
  const next = asked();
  const [project, screen] = [next.project ?? now.project, next.screen];
  if (project === now.project && sameScreen(screen, now.screen)) {
    move({ screen });
    return;
  }
  if (!hasUnsaved() && refusedNow().length === 0) {
    move(anew(project, screen));
    return;
  }
  window.history.go(-steps);
  leaveThen(() => {
    forgetEdits();
    window.history.go(steps);
  });
}

export function go(screen: Screen): void {
  leaveThen(() => open(place.get().project, screen));
}

// Open a block that the server or a schema names, if its folder has screens
export function openBlock(folder: string, name: string): void {
  if (isBlockFolder(folder)) go({ kind: 'block', folder, name });
}

// Open a project (null: none), at its home
export function openProject(path: string | null): void {
  leaveThen(() => open(path, HOME));
}

// Open a section: where it was left, else at its overview
export function openSection(key: SectionKey): void {
  const { project } = place.get();
  const left = project === null ? undefined : memoryNow().places[project]?.[key];
  go(key === 'home' ? HOME : (left ?? { kind: 'section', key }));
}

// Open a block just made, its name to be typed (its maker asked to leave the
// screen, see leaveThen)
export function openNew({ folder, name }: Block): void {
  open(place.get().project, { kind: 'block', folder, name }, true);
}

// Open the screen again, without its edits
export function reopen(): void {
  const { project, screen } = place.get();
  open(project, screen);
}

// Show a run of the fit on the screen, by its number (null: the next one):
// the same screen, with its edits; at an address of its own, or in the place
// of the run shown before (replace)
export function showRun(run: number | null, replace = false): void {
  const { screen } = place.get();
  if (screen.kind !== 'block' || (screen.run ?? null) === run) return;
  move({ screen: { ...screen, run: run ?? undefined } }, !replace);
}

// The projects that the workspace has: the open one, if it is no longer
// among them, is open by its new name, or closed
export function followProjects(paths: string[]): void {
  changeMemory((memory) => withProjectsOf(memory, paths));
  const { project, isRecalled } = place.get();
  if (project === null) return;
  const now = projectNow(memoryNow(), project, paths);
  if (now === project && !isRecalled) return;
  move({ project: now, missing: now === null && !isRecalled ? project : null, isRecalled: false });
}

// A project was deleted: if it was open, none is, and the edits of its screen are
// gone with it (asked about before, see leaveThen)
export function projectDeleted(path: string): void {
  changeMemory((memory) => withProjectMoved(memory, path, null));
  if (place.get().project === path) open(null, HOME);
}

// A block of a project was renamed (to: its new name) or deleted (null): its
// own screen stays, as renamed, or the home shows
export function blockMoved(project: string, block: Block, to: string | null): void {
  changeMemory((memory) => withBlockMoved(memory, project, block, to));
  const { project: open, screen } = place.get();
  const now = screenMoved(screen, block, to);
  if (open !== project || now === screen) return;
  move(now === null ? anew(project, HOME) : { screen: now, isNew: false });
}
