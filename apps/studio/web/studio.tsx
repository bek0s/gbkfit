// The state of the Studio that its parts share: the open project, the
// screen on the stage, the projects and the blocks opened last, where each
// section was left, the folder where a new block is being made (see
// shell/Making), and what is being searched (see shell/GoTo). The address
// follows the project and the screen (see shell/navigation), and opens
// them. Leaving a screen whose edits are not saved asks first, in a
// dialog; so does saving over what changed elsewhere.
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { useProjects } from './api/queries';
import { ofWorkspace, workspace } from './api/workspace';
import { Button } from './components/ui/basics';
import { Dialog } from './components/ui/overlays';
import { forgetRefused, refusedNow } from './components/ui/refused';
import { address, nameNow, parseAddress, sameScreen, type Screen } from './shell/navigation';
import { latestFirst, useRemembered } from './components/remember';
import { sectionOf, type SectionKey } from './shell/sections';
import { useTrail } from './shell/trail';
import type { Block } from './screens/users';

// The projects, and the blocks of each, remembered as opened: more than
// are shown at first, so that others take the place of those taken off
const REMEMBERED = 40;

// Something opened, and when (ISO 8601)
type Opened<T> = T & { at: string };

// What is searched: all, what was opened last, the projects, or a section
export type Searched = 'all' | 'recent' | 'projects' | SectionKey;

// What was renamed: the projects, and the blocks of each by their folder,
// each old name with the next
interface Renames {
  projects: Record<string, string>;
  blocks: Record<string, Record<string, Record<string, string>>>;
}

interface Studio {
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
  // The new block that a dialog is about (see shell/Making; failed: why it
  // could not be made; null: no dialog)
  adding: { folder: string; failed?: string } | null;
  setAdding: (block: { folder: string; failed?: string } | null) => void;
  // What Go to searches, while it is open (null: closed)
  searching: Searched | null;
  search: (what: Searched | null) => void;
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
  // Whether the screen has edits not saved, which leaving it asks about
  // (see useUnsaved)
  setUnsaved: (unsaved: boolean) => void;
  // Ask what to do with edits whose block changed elsewhere since they
  // started (null: nothing, the dialog was closed)
  askChanged: () => Promise<ChangedAnswer | null>;
  // Ask where to save the edits of a block that several others use (see
  // screens/Shared; null: nowhere, the dialog was closed); and what is
  // asked now (null: nothing)
  askShared: (block: SharedBlock) => Promise<SharedAnswer | null>;
  sharing: Sharing | null;
  // Open the screen again, without its edits
  reopen: () => void;
}

type ChangedAnswer = 'reload' | 'overwrite';

// A block that is saved, what uses it, and whether the save changes the data
// or the model of their fits, which those with results then cannot run
// again
interface SharedBlock extends Block {
  users: Block[];
  locksRuns: boolean;
}
// (in all that use it, or as a new block)
export type SharedAnswer = 'all' | 'new';
export type Sharing = SharedBlock & { answer: (answer: SharedAnswer | null) => void };

const StudioContext = createContext<Studio | null>(null);

export function useStudio(): Studio {
  const studio = useContext(StudioContext);
  if (studio === null) throw new Error('useStudio is used out of a StudioProvider');
  return studio;
}

// What the address of the page asks for: of a workspace that is itself a
// project ('.'), always that one, and of another never (e.g. the server
// was started inside a project before)
function addressNow() {
  const { project, screen } = parseAddress(window.location.hash);
  if (workspace().is_project) return { project: '.', screen };
  return { project: project === '.' ? null : project, screen };
}

export function StudioProvider({ children }: { children: ReactNode }) {
  const projects = useProjects();
  const [start] = useState(addressNow);
  const [project, setProject] = useRemembered<string | null>(
    ofWorkspace('project'),
    null,
    start.project,
  );
  const [missing, setMissing] = useState<string | null>(null);
  const [recent, setRecent] = useRemembered<Opened<{ path: string }>[]>(
    ofWorkspace('opened-projects'),
    [],
  );
  const [visited, setVisited] = useRemembered<Record<string, Opened<{ screen: Screen }>[]>>(
    ofWorkspace('opened'),
    {},
  );
  const [places, setPlaces] = useRemembered<Record<string, Partial<Record<SectionKey, Screen>>>>(
    ofWorkspace('places'),
    {},
  );
  const [renames, setRenames] = useRemembered<Renames>(ofWorkspace('renames'), {
    projects: {},
    blocks: {},
  });
  const [screen, setScreen] = useState<Screen>(start.screen);
  const [screenKey, setScreenKey] = useState(0);
  // (another screen shown, of another key)
  const showScreen = useCallback((next: Screen) => {
    setScreen(next);
    setScreenKey((key) => key + 1);
  }, []);
  const [unnamed, setUnnamed] = useState<Studio['unnamed']>(null);
  const [adding, setAdding] = useState<Studio['adding']>(null);
  const [searching, search] = useState<Searched | null>(null);
  const { canGoBack, canGoForward, push, moved } = useTrail();

  // (the screen has edits not saved, or numbers typed that no field can
  // take: what leaves it is asked first, and done once the user leaves)
  const unsaved = useRef(false);
  const loses = () => unsaved.current || refusedNow().length > 0;
  const lose = () => {
    unsaved.current = false;
    forgetRefused();
  };
  const setUnsaved = useCallback((value: boolean) => {
    unsaved.current = value;
  }, []);
  const [asking, setAsking] = useState<{ leave: () => void } | null>(null);
  const leaving = useCallback((leave: () => void) => {
    if (!loses()) leave();
    else setAsking({ leave });
  }, []);

  const reopen = useCallback(() => {
    lose();
    setScreenKey((key) => key + 1);
  }, []);

  const [changed, setChanged] = useState<{ answer: (answer: ChangedAnswer | null) => void } | null>(
    null,
  );
  const askChanged = useCallback(
    () => new Promise<ChangedAnswer | null>((answer) => setChanged({ answer })),
    [],
  );
  const answerChanged = (answer: ChangedAnswer | null) => {
    setChanged(null);
    changed?.answer(answer);
  };
  const [sharing, setSharing] = useState<Sharing | null>(null);
  const askShared = useCallback(
    (block: SharedBlock) =>
      new Promise<SharedAnswer | null>((resolve) =>
        setSharing({
          ...block,
          answer: (answer) => {
            setSharing(null);
            resolve(answer);
          },
        }),
      ),
    [],
  );

  // (back and forward ask first too: until the user leaves, the address
  // goes back to the screen, an entry after the one asked for; leaving
  // goes back to that one, so that the history stays as it was made)
  const shown = useRef({ project, screen });
  shown.current = { project, screen };
  useEffect(() => {
    const onPop = () => {
      moved();
      const asked = addressNow();
      const next = { ...asked, project: asked.project ?? shown.current.project };
      // (the same screen, e.g. of a fit that shows another run: it stays,
      // with its edits)
      if (next.project === shown.current.project && sameScreen(next.screen, shown.current.screen)) {
        setScreen(next.screen);
        return;
      }
      if (!loses()) {
        setProject(next.project);
        showScreen(next.screen);
        return;
      }
      push(address(shown.current.project, shown.current.screen));
      setAsking({
        leave: () => {
          lose();
          window.history.back();
        },
      });
    };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, [setProject, showScreen, push, moved]);

  // (projects gone from the workspace are closed and forgotten; one that
  // was renamed opens by its name now; one that was only remembered as the
  // page started is not missed)
  const remembered = useRef(start.project === null);
  useEffect(() => {
    const found = projects.data;
    if (found === undefined) return;
    if (project !== null && !found.includes(project)) {
      const now = nameNow(project, renames.projects, (path) => found.includes(path));
      setProject(now);
      if (now === null && !remembered.current) setMissing(project);
    }
    remembered.current = false;
    if (recent.some(({ path }) => !found.includes(path)))
      setRecent(recent.filter(({ path }) => found.includes(path)));
  }, [projects.data, project, recent, renames, setProject, setRecent]);

  // (the address says what is shown, also where it did not: e.g. an
  // address without a project, or of a block renamed since)
  useEffect(() => {
    const now = address(project, screen);
    if (window.location.hash !== now) window.history.replaceState(window.history.state, '', now);
  }, [project, screen]);

  const open = useCallback(
    (path: string | null, next: Screen) => {
      lose();
      setProject(path);
      setMissing(null);
      showScreen(next);
      // (the same address is no new entry of the history)
      const to = address(path, next);
      if (to !== window.location.hash) push(to);
    },
    [setProject, showScreen, push],
  );
  // (a screen of a project shown, once the user leaves the last one)
  const show = useCallback(
    (path: string | null, next: Screen) => leaving(() => open(path, next)),
    [leaving, open],
  );

  const go = useCallback((next: Screen) => show(project, next), [project, show]);
  const goToNew = useCallback(
    (make: () => Promise<Screen>, takesEdits = false) => {
      const show = () =>
        void make().then(
          (made) => open(project, made),
          () => undefined,
        );
      if (takesEdits && refusedNow().length === 0) show();
      else leaving(show);
    },
    [leaving, open, project],
  );
  const openProject = useCallback((path: string | null) => show(path, { kind: 'home' }), [show]);

  const showRun = useCallback(
    (run: number | null, replace = false) => {
      if (screen.kind !== 'block' || (screen.run ?? null) === run) return;
      const next = { ...screen, run: run ?? undefined };
      setScreen(next);
      if (!replace) push(address(project, next));
    },
    [project, screen, push],
  );

  // (a project shown is the latest of the recent ones, a block shown is a
  // block visited, and a block or an overview shown is where its section
  // is left, however it came: by a click, by the address, or back and
  // forth in the history)
  useEffect(() => {
    if (project !== null)
      setRecent((all) =>
        latestFirst(
          all,
          { path: project, at: new Date().toISOString() },
          REMEMBERED,
          (a, b) => a.path === b.path,
        ),
      );
  }, [project, setRecent]);
  useEffect(() => {
    if (project === null) return;
    if (screen.kind === 'block') {
      const visit = { screen, at: new Date().toISOString() };
      setVisited((all) => ({
        ...all,
        [project]: latestFirst(all[project] ?? [], visit, REMEMBERED, (a, b) =>
          sameScreen(a.screen, b.screen),
        ),
      }));
    }
    if (screen.kind === 'block' || screen.kind === 'section') {
      setPlaces((all) => ({ ...all, [project]: { ...all[project], [sectionOf(screen)]: screen } }));
    }
  }, [project, screen, setVisited, setPlaces]);

  const forgetProject = useCallback(
    (path: string) => setRecent((all) => all.filter((each) => each.path !== path)),
    [setRecent],
  );
  const forgetVisit = useCallback(
    (gone: Screen) =>
      project !== null &&
      setVisited((all) => ({
        ...all,
        [project]: (all[project] ?? []).filter((each) => !sameScreen(each.screen, gone)),
      })),
    [project, setVisited],
  );

  const movedProject = useCallback(
    (path: string, to: string | null) => {
      setRecent((all) =>
        to === null
          ? all.filter((each) => each.path !== path)
          : all.map((each) => (each.path === path ? { ...each, path: to } : each)),
      );
      const follow = <T,>({ [path]: moved, ...others }: Record<string, T>) =>
        to === null || moved === undefined ? others : { ...others, [to]: moved };
      setVisited(follow);
      setPlaces(follow);
      setRenames((all) => ({
        projects: to === null ? all.projects : { ...all.projects, [path]: to },
        blocks: follow(all.blocks),
      }));
      if (project === path) openProject(to);
    },
    [project, openProject, setRecent, setVisited, setPlaces, setRenames],
  );

  const movedBlock = useCallback(
    (folder: string, name: string, to: string | null) => {
      if (project === null) return;
      const block: Screen = { kind: 'block', folder, name };
      const was = (other: Screen) => sameScreen(other, block);
      // (a screen as it is now, with the run it shows; null: gone)
      const now = (other: Screen): Screen | null =>
        !was(other) ? other : to === null ? null : { ...other, ...block, name: to };
      setVisited((all) => ({
        ...all,
        [project]: (all[project] ?? []).flatMap((each) => {
          const next = now(each.screen);
          return next === null ? [] : [{ ...each, screen: next }];
        }),
      }));
      // (a section left at the block: at it renamed, or at nothing)
      setPlaces((all) => {
        const key = sectionOf(block);
        const place = all[project]?.[key];
        if (place === undefined || !was(place)) return all;
        const { [key]: _gone, ...others } = all[project] ?? {};
        const next = now(place);
        return { ...all, [project]: next ? { ...others, [key]: next } : others };
      });
      if (to !== null) {
        setRenames((all) => {
          const { [project]: ofProject = {}, ...others } = all.blocks;
          return {
            ...all,
            blocks: {
              ...others,
              [project]: { ...ofProject, [folder]: { ...ofProject[folder], [name]: to } },
            },
          };
        });
      }
      // (the screen of the block stays, as renamed; deleted, the home
      // shows)
      const next = now(screen);
      if (next === null) showScreen({ kind: 'home' });
      else setScreen(next);
    },
    [project, screen, setVisited, setPlaces, setRenames, showScreen],
  );

  const renamedTo = useCallback(
    (folder: string, name: string, names: string[]) =>
      nameNow(name, renames.blocks[project ?? '']?.[folder] ?? {}, (other) =>
        names.includes(other),
      ),
    [project, renames],
  );

  const studio = useMemo<Studio>(
    () => ({
      project,
      openProject,
      missing,
      recent,
      screen,
      screenKey,
      go,
      showRun,
      visited: project === null ? [] : (visited[project] ?? []),
      places: project === null ? {} : (places[project] ?? {}),
      forgetProject,
      forgetVisit,
      goToNew,
      unnamed,
      setUnnamed,
      adding,
      setAdding,
      searching,
      search,
      canGoBack,
      canGoForward,
      movedProject,
      movedBlock,
      renamedTo,
      setUnsaved,
      askChanged,
      askShared,
      sharing,
      reopen,
    }),
    [
      project,
      openProject,
      missing,
      recent,
      screen,
      screenKey,
      go,
      showRun,
      visited,
      places,
      forgetProject,
      forgetVisit,
      goToNew,
      unnamed,
      adding,
      searching,
      canGoBack,
      canGoForward,
      movedProject,
      movedBlock,
      renamedTo,
      setUnsaved,
      askChanged,
      askShared,
      sharing,
      reopen,
    ],
  );
  return (
    <StudioContext.Provider value={studio}>
      {children}
      {asking && (
        <Dialog title="Leave without saving?" onClose={() => setAsking(null)}>
          <div className="dialog-form">
            <p>This screen has edits that are not saved. If you leave it, they are lost.</p>
            <div className="dialog-actions">
              <Button onClick={() => setAsking(null)}>Stay</Button>
              <Button
                kind="danger"
                onClick={() => {
                  setAsking(null);
                  asking.leave();
                }}
              >
                Leave
              </Button>
            </div>
          </div>
        </Dialog>
      )}
      {changed && (
        <Dialog title="Changed elsewhere" onClose={() => answerChanged(null)}>
          <div className="dialog-form">
            <p>
              It was changed in another tab or program after you opened it. Reload drops your edits;
              Overwrite drops the other changes.
            </p>
            <div className="dialog-actions">
              <Button onClick={() => answerChanged(null)}>Cancel</Button>
              <Button onClick={() => answerChanged('reload')}>Reload</Button>
              <Button kind="danger" onClick={() => answerChanged('overwrite')}>
                Overwrite
              </Button>
            </div>
          </div>
        </Dialog>
      )}
    </StudioContext.Provider>
  );
}
