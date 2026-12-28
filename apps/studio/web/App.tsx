// The Studio: the bar (the project, the path to what is shown, Go to in
// the middle, New, and the actions of the screen), the lines under it,
// the rail of its sections down the left, the list of a section (beside
// the rail, if the user asks for it, as wide as its edge is dragged), the
// stage, with one screen at a time, and the bar at the foot (what the
// server does, and what is under the pointer).
import { useCallback, useEffect, useRef, useState, type CSSProperties } from 'react';
import { useServerEvents } from './api/events';
import { useProject } from './api/queries';
import { inSentence } from './components/format';
import { Button } from './components/ui/basics';
import { PlacesProvider } from './components/ui/places';
import { Dataset, NewDataset } from './screens/dataset/DatasetScreen';
import { DatasetsOverview } from './screens/dataset/DatasetsOverview';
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
import { PendingBlock } from './screens/Pending';
import { AskShared } from './screens/Shared';
import { NoiseScreen } from './screens/observation/NoiseScreen';
import { ResponseScreen } from './screens/observation/Response';
import { useRemembered } from './components/remember';
import { Welcome } from './screens/Welcome';
import { Bar } from './shell/Bar';
import { GoTo } from './shell/GoTo';
import { Adding } from './shell/Making';
import { overviewOf, type Screen } from './shell/navigation';
import { Notices } from './shell/Notices';
import { Rail } from './shell/Rail';
import { hasList, LIST_WIDTHS, SectionList, useCtrlKey } from './shell/SectionList';
import { groupOf, kindOf, sectionOf } from './shell/sections';
import { SettingsDialog, useTabMark } from './shell/Settings';
import { StatusBar } from './shell/StatusBar';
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
  const [listing, setListing] = useRemembered('list-pinned', false);
  const [width, setWidth] = useRemembered('list-width', LIST_WIDTHS.start);
  const [settings, setSettings] = useState(false);
  const openSettings = useCallback(() => setSettings(true), []);
  const section = sectionOf(screen);
  const listed = project !== null && listing && hasList(section);
  useTabMark();
  useCtrlKey('b', useCallback(() => setListing((was) => !was), [setListing]));
  return (
    <PlacesProvider>
      <div className="app" data-list={listed || undefined} style={{ '--list': `${width}px` } as CSSProperties}>
        <Bar />
        <Notices connection={connection} />
        <Rail onSettings={openSettings} />
        {listed && <SectionList section={section} width={width} onWidth={setWidth} onHide={() => setListing(false)} />}
        <main className="stage">{project === null ? <Welcome /> : <ScreenView key={screenKey} screen={screen} />}</main>
        <StatusBar connection={connection} />
        <Adding />
        <AskShared />
        <GoTo onSettings={openSettings} />
        {settings && <SettingsDialog onClose={() => setSettings(false)} />}
      </div>
    </PlacesProvider>
  );
}

// The screen shown (made anew as another is shown: see the key of the
// screen, useStudio().screenKey)
function ScreenView({ screen }: { screen: Screen }) {
  const info = useProject(useStudio().project);
  // (nothing until the project is read: a screen would say that it has
  // none of what is not known yet)
  if (!info.data) return info.error && <p className="error screen-error">{info.error.message}</p>;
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
      return <Home />;
    case 'block':
      return <BlockView folder={screen.folder} name={screen.name} />;
    case 'new-dataset':
      return <NewDataset />;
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
  return (
    <section className="screen empty-section">
      <div className="empty-section-body">
        <h1>
          No {inSentence(kindOf(folder))} {name} in the project
        </h1>
        <div className="empty-section-actions">
          <Button onClick={() => go(overviewOf(folder))}>{groupOf(folder)?.title ?? 'Home'}</Button>
        </div>
      </div>
    </section>
  );
}
