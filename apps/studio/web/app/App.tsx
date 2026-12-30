// The Studio.
//
// At the top is the bar with the project, the path to the current screen, Go to, New and the
// actions of the screen. The notices are under it. The rail with the sections is at the left, and
// the stage has one screen at a time. The bar at the foot says what the server does and what is
// under the pointer.
//
// If a screen fails, the rest of the page stays as it is.
import { Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { pieceNow } from '@/entities/location/memory';
import { memoryNow } from '@/entities/location/memoryStore';
import { overviewOf, type Screen } from '@/entities/location/navigation';
import {
  pieceMoved,
  followProjects,
  go,
  usePageLocation,
  useProjectPath,
} from '@/entities/location/pageLocation';
import { PIECE_KINDS, type PieceId } from '@/entities/project/pieceKinds';
import { useProject, useProjects } from '@/entities/project/queries';
import { DraftQuestions } from '@/features/drafts/DraftQuestions';
import { NewPieceDialog } from '@/features/pieces/NewPiece';
import { Welcome } from '@/screens/home/Welcome';
import { inSentence } from '@/shared/lib/format';
import { Button } from '@/shared/ui/button/Button';
import { SlotsProvider } from '@/shared/ui/slots';
import { ErrorBoundary } from '@/shared/ui/state/ErrorBoundary';
import { ScreenFrame, ScreenState } from '@/shared/ui/view/ScreenFrame';
import styles from './App.module.css';
import { Bar } from './frame/Bar';
import { GoTo } from './frame/GoTo';
import { Notices } from './frame/Notices';
import { Rail } from './frame/Rail';
import { SettingsDialog, useTabMark } from './frame/Settings';
import { StatusBar } from './frame/StatusBar';
import { PIECE_SCREENS, NewDatasetScreen, SECTION_SCREENS } from './screens';
import { useStream } from './stream';

export function App() {
  const { project, screen, visit } = usePageLocation();
  const projects = useProjects().data;
  const connection = useStream();
  const [settings, setSettings] = useState(false);
  const openSettings = useCallback(() => setSettings(true), []);
  useTabMark();
  useEffect(() => {
    if (projects) followProjects(projects);
  }, [projects, project]);
  return (
    <SlotsProvider>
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
            <NewPieceDialog project={project} />
            <DraftQuestions project={project} />
          </>
        )}
        <GoTo onSettings={openSettings} />
        {settings && <SettingsDialog onClose={() => setSettings(false)} />}
      </div>
    </SlotsProvider>
  );
}

// The current screen. Each visit makes a new one (see location/pageLocation.ts).
function ScreenView({ screen }: { screen: Screen }) {
  const info = useProject(useProjectPath());
  // Before the project is read, a screen would say that the project has no pieces
  if (!info.data) return <ScreenState error={info.error?.message} />;
  switch (screen.kind) {
    case 'home':
      return <SECTION_SCREENS.home />;
    case 'section': {
      const Overview = SECTION_SCREENS[screen.key];
      return <Overview />;
    }
    case 'piece':
      return <PieceView folder={screen.folder} name={screen.name} />;
    case 'new-dataset':
      return <NewDatasetScreen />;
  }
}

// The screen of a piece. If the project has no piece of this name, e.g. as it was deleted, the page
// says so.
function PieceView({ folder, name }: PieceId) {
  const names = useProject(useProjectPath()).data?.names[folder];
  // Once the piece was found, its screen stays, also while the user renames the piece there
  const found = useRef(false);
  if (names?.includes(name)) found.current = true;
  if (names !== undefined && !found.current)
    return <MissingPiece folder={folder} name={name} names={names} />;
  const Screen = PIECE_SCREENS[folder];
  return <Screen name={name} />;
}

// A piece that the project does not have. If it was renamed, the page goes to its new name. If it
// was made elsewhere, it opens once the project is read again.
function MissingPiece({ folder, name, names }: PieceId & { names: string[] }) {
  const { one, many } = PIECE_KINDS[folder];
  const project = useProjectPath();
  const { refetch } = useProject(project);
  const now = pieceNow(memoryNow(), project, { folder, name }, names);
  useEffect(() => {
    if (now !== null) pieceMoved(project, { folder, name }, now);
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
