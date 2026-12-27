// The Studio: the bar (the project, Go to in the middle, New and the
// activity of the server), the rail of its sections down the left, the
// list of a section (opened over the stage by a click on the rail, or
// pinned beside it, as wide as its edge is dragged), and the stage, with
// one screen at a time.
import { useCallback, useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import { useServerEvents } from './api/events';
import { useProject } from './api/queries';
import { inSentence } from './components/format';
import { Logo } from './components/icons';
import { ProblemSign } from './components/Problems';
import { Button } from './components/ui/basics';
import { Dataset, NewDataset } from './screens/dataset/DatasetScreen';
import { DatasetsOverview } from './screens/dataset/DatasetsOverview';
import { isKind } from './screens/dataset/model';
import { GalaxiesOverview } from './screens/galaxy/GalaxiesOverview';
import { GalaxyScreen } from './screens/galaxy/GalaxyScreen';
import { Home } from './screens/Home';
import { ObservationScreen } from './screens/observation/ObservationScreen';
import { CompareOverview } from './screens/compare/CompareOverview';
import { CompareScreen } from './screens/compare/CompareScreen';
import { FitScreen } from './screens/fit/FitScreen';
import { FitsOverview } from './screens/fit/FitsOverview';
import { FitterScreen } from './screens/fit/FitterScreen';
import { LensesOverview } from './screens/lens/LensesOverview';
import { ObservationsOverview } from './screens/observation/ObservationsOverview';
import { LensScreen } from './screens/lens/LensScreen';
import { Pending, PendingBlock } from './screens/Pending';
import { NoiseScreen } from './screens/observation/NoiseScreen';
import { ResponseScreen } from './screens/observation/Response';
import { useRemembered } from './components/remember';
import { Welcome } from './screens/Welcome';
import { ActivityPill } from './shell/Activity';
import { Adding, GoTo, NewMenu } from './shell/Making';
import type { Screen } from './shell/navigation';
import { ProjectMenu } from './shell/ProjectMenu';
import { Rail } from './shell/Rail';
import { hasList, LIST_WIDTHS, SectionList, useCtrlKey } from './shell/SectionList';
import { kindOf, sectionNamed, sectionOf, sectionOfFolder, type SectionKey } from './shell/sections';
import { StudioProvider, useStudio } from './studio';

export function App() {
  return (
    <StudioProvider>
      <Layout />
    </StudioProvider>
  );
}

function Layout() {
  const { project, screen, screenKey } = useStudio();
  const connection = useServerEvents();
  const [pinned, setPinned] = useRemembered('list-pinned', false);
  const [width, setWidth] = useRemembered('list-width', LIST_WIDTHS.start);
  const [peeking, setPeeking] = useState<SectionKey | null>(null);
  const closing = useRef<number | undefined>(undefined);
  const current = sectionOf(screen);
  const listed = project !== null && pinned && hasList(current);
  // (the list over the screen stays while the mouse is on it or on the
  // rail, and goes a moment after it leaves both)
  const stay = () => window.clearTimeout(closing.current);
  const leave = () => {
    stay();
    closing.current = window.setTimeout(() => setPeeking(null), 300);
  };
  // (a click on the rail shows the list of its section over the screen; a
  // second click on it hides it)
  const peek = (key: SectionKey) => {
    stay();
    setPeeking((was) => (!pinned && project !== null && hasList(key) && was !== key ? key : null));
  };
  const pin = (next: boolean) => {
    setPinned(next);
    setPeeking(null);
  };
  useCtrlKey('b', useCallback(() => pin(!pinned), [pinned])); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => event.key === 'Escape' && setPeeking(null);
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
  return (
    <div className="app" data-list={listed ? 'pinned' : 'none'} style={{ '--list': `${width}px` } as CSSProperties}>
      <header className="bar">
        <div className="bar-start">
          <div className="logo">
            <Logo />
            <span className="logo-text">
              GBKFIT <span>Studio</span>
            </span>
          </div>
          <div className="bar-project">
            <ProjectMenu />
          </div>
        </div>
        <GoTo />
        <div className="bar-end">
          <NewMenu />
          <ActivityPill connection={connection} />
        </div>
      </header>
      <div className="app-notices">
        {connection === 'disconnected' && <Notice>Not connected to the server: nothing can be saved or run until it is back.</Notice>}
        {connection === 'refused' && <Notice>Not connected: the server was started again. Open the link that it prints.</Notice>}
      </div>
      <Rail onPeek={peek} onLeave={leave} />
      {listed && <SectionList section={current} pinned onPin={pin} onOpen={() => undefined} width={width} onWidth={setWidth} />}
      <main className="stage">
        {peeking !== null && (
          <div className="list-flyout" onMouseEnter={stay} onMouseLeave={leave}>
            <SectionList section={peeking} pinned={false} onPin={pin} onOpen={() => setPeeking(null)} />
          </div>
        )}
        {project === null ? <Welcome /> : <ScreenView key={screenKey} screen={screen} />}
      </main>
      <Adding />
    </div>
  );
}

// What concerns every screen, on a line under the bar
function Notice({ children }: { children: ReactNode }) {
  return (
    <div className="app-notice" role="alert">
      <ProblemSign severity="error" />
      {children}
    </div>
  );
}

// The screen shown (made anew as another is shown: see the key of the
// screen, useStudio().screenKey)
function ScreenView({ screen }: { screen: Screen }) {
  switch (screen.kind) {
    case 'home':
      return <Home />;
    case 'section':
      if (screen.key === 'fit') return <FitsOverview />;
      if (screen.key === 'compare') return <CompareOverview />;
      if (screen.key === 'data') return <DatasetsOverview />;
      if (screen.key === 'galaxies') return <GalaxiesOverview />;
      if (screen.key === 'lenses') return <LensesOverview />;
      if (screen.key === 'observations') return <ObservationsOverview />;
      return <EmptySection section={screen.key} />;
    case 'block':
      return <BlockView folder={screen.folder} name={screen.name} />;
    case 'new-dataset':
      if (!isKind(screen.data)) return <Pending eyebrow="New dataset" title="This kind of data comes later" />;
      return <NewDataset kind={screen.data} />;
  }
}

// The screen of a block, or that the project has none of its name (e.g.
// from the address of one since deleted)
function BlockView({ folder, name }: { folder: string; name: string }) {
  const { project } = useStudio();
  const names = useProject(project).data?.pieces[folder];
  // (found once, its screen stays, also while the block is renamed on it)
  const found = useRef(false);
  if (names?.includes(name)) found.current = true;
  if (names !== undefined && !found.current) return <MissingBlock folder={folder} name={name} names={names} />;
  if (folder === 'datasets') return <Dataset name={name} />;
  if (folder === 'psfs') return <ResponseScreen family="psf" name={name} />;
  if (folder === 'lsfs') return <ResponseScreen family="lsf" name={name} />;
  if (folder === 'galaxies') return <GalaxyScreen name={name} />;
  if (folder === 'observations') return <ObservationScreen name={name} />;
  if (folder === 'lenses') return <LensScreen name={name} />;
  if (folder === 'noise') return <NoiseScreen name={name} />;
  if (folder === 'comparisons') return <CompareScreen name={name} />;
  if (folder === 'setups') return <FitScreen name={name} />;
  if (folder === 'fitters') return <FitterScreen name={name} />;
  return <PendingBlock folder={folder} name={name} />;
}

// A block that the project does not have: one renamed since opens by its
// name now, one made since (elsewhere) once the project is read again
function MissingBlock({ folder, name, names }: { folder: string; name: string; names: string[] }) {
  const { project, go, renamedTo, movedBlock } = useStudio();
  const { refetch } = useProject(project);
  const now = renamedTo(folder, name, names);
  useEffect(() => {
    if (now !== null) movedBlock(folder, name, now);
    else void refetch();
  }, [now]); // eslint-disable-line react-hooks/exhaustive-deps
  if (now !== null) return null;
  const section = sectionNamed(sectionOfFolder(folder));
  return (
    <section className="screen empty-section">
      <div className="empty-section-body">
        <h1>
          No {inSentence(kindOf(folder))} {name} in the project
        </h1>
        <div className="empty-section-actions">
          <Button onClick={() => go({ kind: 'section', key: section.key })}>{section.overview?.title ?? section.title}</Button>
        </div>
      </div>
    </section>
  );
}

// A section of blocks with none: what it holds, and how to make the first
function EmptySection({ section }: { section: SectionKey }) {
  const { startAdding } = useStudio();
  const { title, groups } = sectionNamed(section);
  return (
    <section className="screen empty-section">
      <div className="empty-section-body">
        <h1>No {title.toLowerCase()} yet</h1>
        <div className="empty-section-actions">
          {groups.map((group) => (
            <Button key={group.folder} kind={group === groups[0] ? 'primary' : undefined} onClick={() => startAdding(group.folder)}>
              New {group.kind.toLowerCase()}…
            </Button>
          ))}
        </div>
      </div>
    </section>
  );
}
