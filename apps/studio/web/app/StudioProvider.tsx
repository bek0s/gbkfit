// What keeps the state that the parts of the Studio share (see
// project/studio). The address follows the project and the screen (see
// project/navigation), and opens them. Leaving a screen whose edits are
// not saved asks first, in a dialog; so does saving over what changed
// elsewhere.
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import {
  blockNow,
  projectNow,
  screenMoved,
  withBlockMoved,
  withoutBlock,
  withoutProject,
  withProjectMoved,
  withProjectsOf,
  withShown,
} from '@/entities/project/memory';
import { changeMemory, memoryNow, useMemory } from '@/entities/project/memoryStore';
import { address, parseAddress, sameScreen, type Screen } from '@/entities/project/navigation';
import {
  StudioContext,
  type ChangedAnswer,
  type Searched,
  type SharedAnswer,
  type SharedBlock,
  type Sharing,
  type Studio,
} from '@/entities/project/studio';
import { useProjects } from '@/shared/api/queries';
import { workspace } from '@/shared/api/workspace';
import { Button } from '@/shared/ui/button/buttons';
import { forgetRefused, refusedNow } from '@/shared/ui/field/refused';
import { Dialog } from '@/shared/ui/overlay/overlays';
import { useTrail } from './trail';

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
  const [project, setProject] = useState(start.project ?? memoryNow().project);
  const [missing, setMissing] = useState<string | null>(null);
  const memory = useMemory();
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
  }, [showScreen, push, moved]);

  // (projects gone from the workspace are closed and forgotten; one that
  // was renamed opens by its name now; one that was only remembered as the
  // page started is not missed)
  const remembered = useRef(start.project === null);
  useEffect(() => {
    const found = projects.data;
    if (found === undefined) return;
    if (project !== null && !found.includes(project)) {
      const now = projectNow(memory, project, found);
      setProject(now);
      if (now === null && !remembered.current) setMissing(project);
    }
    remembered.current = false;
    changeMemory((all) => withProjectsOf(all, found));
  }, [projects.data, project, memory]);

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
    [showScreen, push],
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

  // (however it came to be shown: by a click, by the address, or back and
  // forth in the history; as the page starts, none is open before it)
  const isStart = useRef(true);
  useEffect(() => {
    const before = isStart.current ? { project: null } : {};
    isStart.current = false;
    changeMemory((all) =>
      withShown({ ...all, ...before }, { project, screen }, new Date().toISOString()),
    );
  }, [project, screen]);

  const forgetProject = useCallback(
    (path: string) => changeMemory((all) => withoutProject(all, path)),
    [],
  );
  const forgetVisit = useCallback(
    (gone: Screen) => {
      if (project !== null) changeMemory((all) => withoutBlock(all, project, gone));
    },
    [project],
  );

  const movedProject = useCallback(
    (path: string, to: string | null) => {
      changeMemory((all) => withProjectMoved(all, path, to));
      if (project === path) openProject(to);
    },
    [project, openProject],
  );

  const movedBlock = useCallback(
    (folder: string, name: string, to: string | null) => {
      if (project === null) return;
      changeMemory((all) => withBlockMoved(all, project, { folder, name }, to));
      // (the screen of the block stays, as renamed; deleted, the home
      // shows)
      const next = screenMoved(screen, { folder, name }, to);
      if (next === null) showScreen({ kind: 'home' });
      else setScreen(next);
    },
    [project, screen, showScreen],
  );

  const renamedTo = useCallback(
    (folder: string, name: string, names: string[]) =>
      blockNow(memory, project ?? '', { folder, name }, names),
    [project, memory],
  );

  const studio = useMemo<Studio>(
    () => ({
      project,
      openProject,
      missing,
      recent: memory.projects,
      screen,
      screenKey,
      go,
      showRun,
      visited: project === null ? [] : (memory.blocks[project] ?? []),
      places: project === null ? {} : (memory.places[project] ?? {}),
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
      memory,
      screen,
      screenKey,
      go,
      showRun,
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
