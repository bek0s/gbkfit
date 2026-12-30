// The Studio: the bar (the project, the path to what is shown, Go to in
// the middle, New, and the actions of the screen), the lines under it,
// the rail of its sections down the left, the stage, with one screen at a
// time, and the bar at the foot (what the server does, and what is under
// the pointer). A screen that fails leaves the rest as it is.
import { Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { blockNow } from '@/entities/location/memory';
import { memoryNow } from '@/entities/location/memoryStore';
import { overviewOf, type Screen } from '@/entities/location/navigation';
import {
  blockMoved,
  followProjects,
  go,
  usePlace,
  useProjectPath,
} from '@/entities/location/place';
import { BLOCK_KINDS, type Block } from '@/entities/project/blockKinds';
import { useProject, useProjects } from '@/entities/project/queries';
import { NewBlockDialog } from '@/features/blocks/NewBlock';
import { DraftQuestions } from '@/features/drafts/DraftQuestions';
import { Welcome } from '@/screens/home/Welcome';
import { inSentence } from '@/shared/lib/format';
import { Button } from '@/shared/ui/button/Button';
import { PlacesProvider } from '@/shared/ui/slots';
import { ErrorBoundary } from '@/shared/ui/state/ErrorBoundary';
import { ScreenFrame, ScreenState } from '@/shared/ui/view/ScreenFrame';
import styles from './App.module.css';
import { Bar } from './frame/Bar';
import { GoTo } from './frame/GoTo';
import { Notices } from './frame/Notices';
import { Rail } from './frame/Rail';
import { SettingsDialog, useTabMark } from './frame/Settings';
import { StatusBar } from './frame/StatusBar';
import { BLOCK_SCREENS, NewDatasetScreen, SECTION_SCREENS } from './screens';
import { useStream } from './stream';

export function App() {
  const { project, screen, visit } = usePlace();
  const projects = useProjects().data;
  const connection = useStream();
  const [settings, setSettings] = useState(false);
  const openSettings = useCallback(() => setSettings(true), []);
  useTabMark();
  useEffect(() => {
    if (projects) followProjects(projects);
  }, [projects, project]);
  return (
    <PlacesProvider>
      <div className={styles.app}>
        <Bar />
        <Notices connection={connection} />
        <Rail onSettings={openSettings} />
        <main className={styles.stage}>
          <ErrorBoundary
            key={visit}
            failed={(message) => <ScreenState error={`The screen failed: ${message}`} />}
          >
            {project === null ? (
              <Welcome />
            ) : (
              <Suspense>
                <ScreenView screen={screen} />
              </Suspense>
            )}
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

// The screen shown (made anew at each visit, see location/place)
function ScreenView({ screen }: { screen: Screen }) {
  const info = useProject(useProjectPath());
  // (nothing until the project is read: a screen would say that it has
  // none of what is not known yet)
  if (!info.data) return <ScreenState error={info.error?.message} />;
  switch (screen.kind) {
    case 'home':
      return <SECTION_SCREENS.home />;
    case 'section': {
      const Overview = SECTION_SCREENS[screen.key];
      return <Overview />;
    }
    case 'block':
      return <BlockView folder={screen.folder} name={screen.name} />;
    case 'new-dataset':
      return <NewDatasetScreen />;
  }
}

// The screen of a block, or that the project has none of its name (e.g.
// from the address of one since deleted)
function BlockView({ folder, name }: Block) {
  const names = useProject(useProjectPath()).data?.names[folder];
  // (found once, its screen stays, also while the block is renamed on it)
  const found = useRef(false);
  if (names?.includes(name)) found.current = true;
  if (names !== undefined && !found.current)
    return <MissingBlock folder={folder} name={name} names={names} />;
  const Screen = BLOCK_SCREENS[folder];
  return <Screen name={name} />;
}

// A block that the project does not have: one renamed since opens by its
// name now, one made since (elsewhere) once the project is read again
function MissingBlock({ folder, name, names }: Block & { names: string[] }) {
  const { one, many } = BLOCK_KINDS[folder];
  const project = useProjectPath();
  const { refetch } = useProject(project);
  const now = blockNow(memoryNow(), project, { folder, name }, names);
  useEffect(() => {
    if (now !== null) blockMoved(project, { folder, name }, now);
    else void refetch();
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- once for each name
  }, [now]);
  if (now !== null) return null;
  return (
    <ScreenFrame>
      <div className={styles.missing}>
        <h1>
          No {inSentence(one)} {name} in the project
        </h1>
        <div className={styles.actions}>
          <Button onClick={() => go(overviewOf(folder))}>{many}</Button>
        </div>
      </div>
    </ScreenFrame>
  );
}
