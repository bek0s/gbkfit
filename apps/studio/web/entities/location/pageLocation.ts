// The location of the user: the open project and the shown screen. The location and the address of
// the page always agree (see navigation.ts). All parts of the page use the functions here to go
// somewhere else. If the screen has unsaved edits, the user is asked before leaving it.
import { hasScreen, type PieceId } from '@/entities/project/pieceKinds';
import { workspace } from '@/shared/api/workspace';
import { arrivedAt, pushEntry, replaceEntry, startEntries } from '@/shared/lib/entries';
import { createQuestion } from '@/shared/lib/question';
import { createStore, useStore } from '@/shared/lib/store';
import { forgetLosses, wouldLose } from '@/shared/lib/unsaved';
import {
  projectNow,
  screenMoved,
  withPieceMoved,
  withProjectMoved,
  withProjectsOf,
  withShown,
} from './memory';
import { changeMemory, memoryNow, recallMemory } from './memoryStore';
import { address, parseAddress, sameScreen, type Screen } from './navigation';
import type { SectionKey } from './sections';

interface PageLocation {
  // The path of the open project in the workspace; null if none is open
  project: string | null;
  screen: Screen;
  // A number that is different for each opened screen, so that every screen starts anew. It stays
  // the same when the piece is renamed or another run is shown, so that the screen keeps its edits.
  visit: number;
  // Whether the piece was just created. Its screen then opens with the field for its name.
  isNew: boolean;
  // The project that was asked for but is not in the workspace; null if there is none
  missing: string | null;
  // Whether the project was not asked for, but is the one that was open last. The user is not told
  // if it is missing.
  isRecalled: boolean;
}

const HOME: Screen = { kind: 'home' };

const pageLocation = createStore<PageLocation>({
  project: null,
  screen: HOME,
  visit: 0,
  isNew: false,
  missing: null,
  isRecalled: false,
});

export const usePageLocation = () => useStore(pageLocation);
export const pageLocationNow = () => pageLocation.get();

// The path of the open project, for components that only exist while a project is open
export function useProjectPath(): string {
  const { project } = usePageLocation();
  if (project === null) throw new Error('No project is open');
  return project;
}

// Start at the address of the page, or in the project that was open last. The workspace must be
// known (see api/workspace.ts).
export function startPageLocation(): void {
  recallMemory();
  startEntries();
  const { project, screen } = asked();
  const recalled = memoryNow().project;
  // No project is open before the first move
  changeMemory((memory) => ({ ...memory, project: null }));
  move({ project: project ?? recalled, screen, isRecalled: project === null });
  window.addEventListener('popstate', arrive);
}

// The project and the screen that the address asks for. If the workspace is itself a project ('.'),
// that project is always used. In any other workspace '.' is ignored; the address then comes from a
// server that was started inside a project.
function asked(): { project: string | null; screen: Screen } {
  const { project, screen } = parseAddress(window.location.hash);
  if (workspace().is_project) return { project: '.', screen };
  return { project: project === '.' ? null : project, screen };
}

// Go to another location. The address of the page changes and the memory is updated. `isEntry`
// makes a new entry in the history of the browser.
function move(changes: Partial<PageLocation>, isEntry = false): void {
  const next = { ...pageLocation.get(), ...changes };
  const to = address(next.project, next.screen);
  if (to !== window.location.hash) (isEntry ? pushEntry : replaceEntry)(to);
  changeMemory((memory) => withShown(memory, next, new Date().toISOString()));
  pageLocation.set(next);
}

// A screen that starts anew, without anything from the previous one
const anew = (project: string | null, screen: Screen): Partial<PageLocation> => ({
  project,
  screen,
  visit: pageLocation.get().visit + 1,
  isNew: false,
  missing: null,
  isRecalled: false,
});

function open(project: string | null, screen: Screen, isNew = false): void {
  forgetLosses();
  move({ ...anew(project, screen), isNew }, true);
}

// The question whether to leave a screen without its edits (see drafts/DraftQuestions)
export const leaving = createQuestion<null, true>();

// Do something that leaves the screen. If unsaved edits or refused numbers would be lost, the user
// is asked first. `takesEdits` says that the edits move along.
export function leaveThen(leave: () => void, takesEdits = false): void {
  if (wouldLose(takesEdits)) void leaving.ask(null).then((leaves) => leaves && leave());
  else leave();
}

// Called when the user goes back or forward in the browser, or types an address. Another run of the
// same fit is shown at once. For another screen, the browser first returns to the present one until
// the user agrees to lose the edits.
function arrive(): void {
  const steps = arrivedAt();
  const now = pageLocation.get();
  const next = asked();
  const [project, screen] = [next.project ?? now.project, next.screen];
  if (project === now.project && sameScreen(screen, now.screen)) {
    move({ screen });
    return;
  }
  if (!wouldLose()) {
    move(anew(project, screen));
    return;
  }
  window.history.go(-steps);
  leaveThen(() => {
    forgetLosses();
    window.history.go(steps);
  });
}

export function go(screen: Screen, takesEdits = false): void {
  leaveThen(() => open(pageLocation.get().project, screen), takesEdits);
}

// Open a piece that the server or a schema names. Nothing happens if pieces of its folder have no
// screen.
export function openPiece(folder: string, name: string): void {
  if (hasScreen(folder)) go({ kind: 'piece', folder, name });
}

// Open the home screen of a project; null closes the project
export function openProject(path: string | null): void {
  leaveThen(() => open(path, HOME));
}

// Open a section at its last screen, or at its overview
export function openSection(key: SectionKey): void {
  const { project } = pageLocation.get();
  const left = project === null ? undefined : memoryNow().places[project]?.[key];
  go(key === 'home' ? HOME : (left ?? { kind: 'section', key }));
}

// Open a piece that was just created, with the field for its name. The code that created it has
// already asked to leave the screen (see leaveThen).
export function openNew({ folder, name }: PieceId): void {
  open(pageLocation.get().project, { kind: 'piece', folder, name }, true);
}

// Open the same screen again, without its edits
export function reopen(): void {
  const { project, screen } = pageLocation.get();
  open(project, screen);
}

// Show a run of the fit on the screen, by its number; null shows the next run. The screen keeps its
// edits. With `replace` the address of the run replaces the one of the previous run in the history.
export function showRun(run: number | null, replace = false): void {
  const { screen } = pageLocation.get();
  if (screen.kind !== 'piece' || (screen.run ?? null) === run) return;
  move({ screen: { ...screen, run: run ?? undefined } }, !replace);
}

// Called with the projects of the workspace. If the open project is not among them any more, it is
// opened under its new name, or closed.
export function followProjects(paths: string[]): void {
  changeMemory((memory) => withProjectsOf(memory, paths));
  const { project, isRecalled } = pageLocation.get();
  if (project === null) return;
  const now = projectNow(memoryNow(), project, paths);
  if (now === project && !isRecalled) return;
  move({ project: now, missing: now === null && !isRecalled ? project : null, isRecalled: false });
}

// Called after a project was deleted. If it was open, it is closed, and the edits of its screen are
// lost. The user was asked about these before (see leaveThen).
export function projectDeleted(path: string): void {
  changeMemory((memory) => withProjectMoved(memory, path, null));
  if (pageLocation.get().project === path) open(null, HOME);
}

// Called after a piece was renamed or deleted. `to` is the new name, or null if it was deleted. The
// screen of a renamed piece stays. For a deleted piece the home screen opens.
export function pieceMoved(project: string, piece: PieceId, to: string | null): void {
  changeMemory((memory) => withPieceMoved(memory, project, piece, to));
  const { project: open, screen } = pageLocation.get();
  const now = screenMoved(screen, piece, to);
  if (open !== project || now === screen) return;
  move(now === null ? anew(project, HOME) : { screen: now, isNew: false });
}
