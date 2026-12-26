// The state of the Studio that its parts share: the open project and the
// recent ones, the screen on the stage, the blocks opened last, where each
// section was left, and the folder where a new block is being made (see
// shell/Making). Leaving a screen whose edits are not saved asks first, in
// a dialog; so does saving over what changed elsewhere.
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { useProjects } from './api/queries';
import { Button } from './components/ui/basics';
import { Dialog } from './components/ui/overlays';
import { address, parseAddress, sameScreen, type Screen } from './shell/navigation';
import { latestFirst, useRemembered } from './components/remember';
import { sectionOf, type SectionKey } from './shell/sections';

// The projects, and the blocks of each, remembered as recent
const RECENT = 6;

export interface Studio {
  // The path of the open project in the workspace (null: none)
  project: string | null;
  openProject: (path: string | null) => void;
  recent: string[];
  screen: Screen;
  // The key of the screen shown: another as another screen is shown; the
  // same as its block is renamed on it, so that the screen stays, with
  // its edits not saved
  screenKey: number;
  go: (screen: Screen) => void;
  // The blocks of the open project opened last, the latest first
  visited: Screen[];
  // Where each section of the open project was left: its screen shown
  // last (a block of it, or its overview), by section
  places: Partial<Record<SectionKey, Screen>>;
  adding: string | null;
  startAdding: (folder: string | null) => void;
  // What the page remembers of a project or a block follows it as it is
  // renamed (to: its new path or name) or deleted (to: null)
  movedProject: (path: string, to: string | null) => void;
  movedBlock: (folder: string, name: string, to: string | null) => void;
  // Whether the screen has edits not saved, which leaving it asks about
  // (see useUnsaved)
  setUnsaved: (unsaved: boolean) => void;
  // Ask what to do with edits whose block changed elsewhere since they
  // started (null: nothing, the dialog was closed)
  askChanged: () => Promise<ChangedAnswer | null>;
  // Open the screen again, without its edits
  reopen: () => void;
}

export type ChangedAnswer = 'reload' | 'overwrite';

const StudioContext = createContext<Studio | null>(null);

export function useStudio(): Studio {
  const studio = useContext(StudioContext);
  if (studio === null) throw new Error('useStudio is used out of a StudioProvider');
  return studio;
}

export function StudioProvider({ children }: { children: ReactNode }) {
  const projects = useProjects();
  const [project, setProject] = useRemembered<string | null>('project', null);
  const [recent, setRecent] = useRemembered<string[]>('recent-projects', []);
  const [visited, setVisited] = useRemembered<Record<string, Screen[]>>('visited', {});
  const [places, setPlaces] = useRemembered<Record<string, Partial<Record<SectionKey, Screen>>>>('places', {});
  const [screen, setScreen] = useState<Screen>(() => parseAddress(window.location.hash));
  const [screenKey, setScreenKey] = useState(0);
  // (another screen shown, of another key)
  const showScreen = useCallback((next: Screen) => {
    setScreen(next);
    setScreenKey((key) => key + 1);
  }, []);
  const [adding, setAdding] = useState<string | null>(null);

  // (the screen has edits not saved: what leaves it is asked first, and
  // done once the user leaves)
  const unsaved = useRef(false);
  const setUnsaved = useCallback((value: boolean) => {
    unsaved.current = value;
  }, []);
  const [asking, setAsking] = useState<{ then: () => void } | null>(null);
  const leaving = useCallback((then: () => void) => {
    if (!unsaved.current) then();
    else setAsking({ then });
  }, []);

  const reopen = useCallback(() => {
    unsaved.current = false;
    setScreenKey((key) => key + 1);
  }, []);

  const [changed, setChanged] = useState<{ answer: (answer: ChangedAnswer | null) => void } | null>(null);
  const askChanged = useCallback(() => new Promise<ChangedAnswer | null>((answer) => setChanged({ answer })), []);
  const answerChanged = (answer: ChangedAnswer | null) => {
    setChanged(null);
    changed?.answer(answer);
  };

  // (back and forward ask first too: until the user leaves, the address
  // goes back to the screen, an entry after the one asked for; leaving
  // goes back to that one, so that the history stays as it was made)
  const shown = useRef(screen);
  shown.current = screen;
  useEffect(() => {
    const onPop = () => {
      const next = parseAddress(window.location.hash);
      if (!unsaved.current) {
        showScreen(next);
        return;
      }
      window.history.pushState(null, '', address(shown.current));
      setAsking({
        then: () => {
          unsaved.current = false;
          window.history.back();
        },
      });
    };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, [showScreen]);

  // (projects gone from the workspace are closed and forgotten)
  useEffect(() => {
    const found = projects.data;
    if (found === undefined) return;
    if (project !== null && !found.includes(project)) setProject(null);
    if (recent.some((path) => !found.includes(path))) setRecent(recent.filter((path) => found.includes(path)));
  }, [projects.data, project, recent, setProject, setRecent]);

  // (a screen shown, and then what follows it, once the user leaves the
  // last one)
  const show = useCallback(
    (next: Screen, then?: () => void) =>
      leaving(() => {
        unsaved.current = false;
        showScreen(next);
        window.history.pushState(null, '', address(next));
        then?.();
      }),
    [leaving, showScreen],
  );

  const go = useCallback((next: Screen) => show(next), [show]);

  // (a block shown is a block visited, and a block or an overview shown is
  // where its section is left, however it came: by a click, by the
  // address, or back and forth in the history)
  useEffect(() => {
    if (project === null) return;
    if (screen.kind === 'block') {
      setVisited((all) => ({ ...all, [project]: latestFirst(all[project] ?? [], screen, RECENT, sameScreen) }));
    }
    if (screen.kind === 'block' || screen.kind === 'section') {
      setPlaces((all) => ({ ...all, [project]: { ...all[project], [sectionOf(screen)]: screen } }));
    }
  }, [project, screen, setVisited, setPlaces]);

  const openProject = useCallback(
    (path: string | null) =>
      show({ kind: 'home' }, () => {
        setProject(path);
        if (path !== null) setRecent((paths) => latestFirst(paths, path, RECENT));
      }),
    [setProject, setRecent, show],
  );

  const movedProject = useCallback(
    (path: string, to: string | null) => {
      setRecent((paths) => (to === null ? paths.filter((p) => p !== path) : paths.map((p) => (p === path ? to : p))));
      const follow = <T,>({ [path]: moved, ...others }: Record<string, T>) => (to === null || moved === undefined ? others : { ...others, [to]: moved });
      setVisited(follow);
      setPlaces(follow);
      if (project === path) openProject(to);
    },
    [project, openProject, setRecent, setVisited, setPlaces],
  );

  const movedBlock = useCallback(
    (folder: string, name: string, to: string | null) => {
      if (project === null) return;
      const was = (other: Screen) => other.kind === 'block' && other.folder === folder && other.name === name;
      const next: Screen | null = to === null ? null : { kind: 'block', folder, name: to };
      setVisited((all) => ({
        ...all,
        [project]: (all[project] ?? []).flatMap((other) => (was(other) ? (next ? [next] : []) : [other])),
      }));
      // (a section left at the block: at it renamed, or at nothing)
      setPlaces((all) => {
        const key = sectionOf({ kind: 'block', folder, name });
        const place = all[project]?.[key];
        if (place === undefined || !was(place)) return all;
        const { [key]: _gone, ...others } = all[project] ?? {};
        return { ...all, [project]: next ? { ...others, [key]: next } : others };
      });
      // (the screen of the block stays, as renamed; deleted, the home
      // shows)
      if (!was(screen)) return;
      if (next !== null) setScreen(next);
      else showScreen({ kind: 'home' });
      window.history.replaceState(null, '', address(next ?? { kind: 'home' }));
    },
    [project, screen, setVisited, setPlaces, showScreen],
  );

  const startAdding = useCallback((folder: string | null) => setAdding(folder), []);

  const studio = useMemo<Studio>(
    () => ({
      project,
      openProject,
      recent,
      screen,
      screenKey,
      go,
      visited: project === null ? [] : (visited[project] ?? []),
      places: project === null ? {} : (places[project] ?? {}),
      adding,
      startAdding,
      movedProject,
      movedBlock,
      setUnsaved,
      askChanged,
      reopen,
    }),
    [project, openProject, recent, screen, screenKey, go, visited, places, adding, startAdding, movedProject, movedBlock, setUnsaved, askChanged, reopen],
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
                  asking.then();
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
            <p>It was changed in another tab or program after you opened it. Reload drops your edits; Overwrite drops the other changes.</p>
            <div className="dialog-actions">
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
