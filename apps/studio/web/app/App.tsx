// The Studio: the bar (the project, the path to what is shown, Go to in
// the middle, New, and the actions of the screen), the lines under it,
// the rail of its sections down the left, the stage, with one screen at a
// time, and the bar at the foot (what the server does, and what is under
// the pointer). A screen that fails leaves the rest as it is.
import { useCallback, useEffect, useRef, useState } from 'react';
import { blockNow } from '@/entities/project/memory';
import { memoryNow } from '@/entities/project/memoryStore';
import { overviewOf, type Screen } from '@/entities/project/navigation';
import { blockMoved, followProjects, go, usePlace, useProjectPath } from '@/entities/project/place';
import { groupOf, kindOf } from '@/entities/project/sections';
import { NewBlockDialog } from '@/features/blocks/NewBlock';
import { DraftQuestions } from '@/features/drafts/DraftQuestions';
import { CompareOverview } from '@/screens/compare/CompareOverview';
import { CompareScreen } from '@/screens/compare/CompareScreen';
import { Dataset, NewDataset } from '@/screens/dataset/DatasetScreen';
import { DatasetsOverview } from '@/screens/dataset/DatasetsOverview';
import { FitScreen } from '@/screens/fit/FitScreen';
import { FitsOverview } from '@/screens/fit/FitsOverview';
import { FitterScreen } from '@/screens/fitter/FitterScreen';
import { GalaxiesOverview } from '@/screens/galaxy/GalaxiesOverview';
import { GalaxyScreen } from '@/screens/galaxy/GalaxyScreen';
import { Home } from '@/screens/home/Home';
import { Welcome } from '@/screens/home/Welcome';
import { LensesOverview } from '@/screens/lens/LensesOverview';
import { LensScreen } from '@/screens/lens/LensScreen';
import { NoiseScreen } from '@/screens/noise/NoiseScreen';
import { ObservationScreen } from '@/screens/observation/ObservationScreen';
import { ObservationsOverview } from '@/screens/observation/ObservationsOverview';
import { ResponseScreen } from '@/screens/response/ResponseScreen';
import { useProject, useProjects } from '@/shared/api/queries';
import { inSentence } from '@/shared/lib/format';
import { Button } from '@/shared/ui/button/buttons';
import { PlacesProvider } from '@/shared/ui/slots';
import { ErrorBoundary } from '@/shared/ui/state/ErrorBoundary';
import { Bar } from './frame/Bar';
import { GoTo } from './frame/GoTo';
import { Notices } from './frame/Notices';
import { Rail } from './frame/Rail';
import { SettingsDialog, useTabMark } from './frame/Settings';
import { StatusBar } from './frame/StatusBar';
import { useServerEvents } from './liveEvents';
import { PendingBlock } from './NoScreenYet';

export function App() {
  const { project, screen, visit } = usePlace();
  const projects = useProjects().data;
  const connection = useServerEvents();
  const [settings, setSettings] = useState(false);
  const openSettings = useCallback(() => setSettings(true), []);
  useTabMark();
  useEffect(() => {
    if (projects) followProjects(projects);
  }, [projects, project]);
  return (
    <PlacesProvider>
      <div className="app">
        <Bar />
        <Notices connection={connection} />
        <Rail onSettings={openSettings} />
        <main className="stage">
          <ErrorBoundary
            key={visit}
            failed={(message) => <p className="error screen-error">The screen failed: {message}</p>}
          >
            {project === null ? <Welcome /> : <ScreenView screen={screen} />}
          </ErrorBoundary>
        </main>
        <StatusBar connection={connection} />
        {project !== null && (
          <>
            <NewBlockDialog project={project} />
            <DraftQuestions project={project} />
          </>
        )}
        <GoTo onSettings={openSettings} />
        {settings && <SettingsDialog onClose={() => setSettings(false)} />}
      </div>
    </PlacesProvider>
  );
}

// The screen shown (made anew at each visit, see project/place)
function ScreenView({ screen }: { screen: Screen }) {
  const info = useProject(useProjectPath());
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
  const names = useProject(useProjectPath()).data?.pieces[folder];
  // (found once, its screen stays, also while the block is renamed on it)
  const found = useRef(false);
  if (names?.includes(name)) found.current = true;
  if (names !== undefined && !found.current)
    return <MissingBlock folder={folder} name={name} names={names} />;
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
  const project = useProjectPath();
  const { refetch } = useProject(project);
  const now = blockNow(memoryNow(), project, { folder, name }, names);
  useEffect(() => {
    if (now !== null) blockMoved({ folder, name }, now);
    else void refetch();
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- once for each name
  }, [now]);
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
