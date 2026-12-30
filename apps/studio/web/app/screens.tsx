// The screens of the stage: the overview of each section, the screen of a piece in each folder, and
// that of a new dataset. The code of each is loaded apart from the page (see lazyScreen).
import type { QueryClient } from '@tanstack/react-query';
import type { Screen } from '@/entities/location/navigation';
import type { SectionKey } from '@/entities/location/sections';
import { pieceQuery } from '@/entities/piece/queries';
import type { ScreenFolder } from '@/entities/project/pieceKinds';
import { projectQuery } from '@/entities/project/queries';
import { lazyScreen, type LazyScreen } from './lazyScreen';

export const SECTION_SCREENS: Record<SectionKey, LazyScreen<object>> = {
  home: lazyScreen(async () => (await import('@/screens/home/Home')).Home),
  data: lazyScreen(
    async () => (await import('@/screens/dataset/DatasetsOverview')).DatasetsOverview,
  ),
  observations: lazyScreen(
    async () => (await import('@/screens/observation/ObservationsOverview')).ObservationsOverview,
  ),
  galaxies: lazyScreen(
    async () => (await import('@/screens/galaxy/GalaxiesOverview')).GalaxiesOverview,
  ),
  lenses: lazyScreen(async () => (await import('@/screens/lens/LensesOverview')).LensesOverview),
  fit: lazyScreen(async () => (await import('@/screens/fit/overview/FitsOverview')).FitsOverview),
  compare: lazyScreen(
    async () => (await import('@/screens/compare/CompareOverview')).CompareOverview,
  ),
};

export const PIECE_SCREENS: Record<ScreenFolder, LazyScreen<{ name: string }>> = {
  datasets: lazyScreen(async () => (await import('@/screens/dataset/DatasetScreen')).DatasetScreen),
  observations: lazyScreen(
    async () => (await import('@/screens/observation/ObservationScreen')).ObservationScreen,
  ),
  psfs: lazyScreen(async () => (await import('@/screens/response/PsfScreen')).PsfScreen),
  lsfs: lazyScreen(async () => (await import('@/screens/response/LsfScreen')).LsfScreen),
  noise: lazyScreen(async () => (await import('@/screens/noise/NoiseScreen')).NoiseScreen),
  galaxies: lazyScreen(async () => (await import('@/screens/galaxy/GalaxyScreen')).GalaxyScreen),
  lenses: lazyScreen(async () => (await import('@/screens/lens/LensScreen')).LensScreen),
  setups: lazyScreen(async () => (await import('@/screens/fit/FitScreen')).FitScreen),
  fitters: lazyScreen(async () => (await import('@/screens/fitter/FitterScreen')).FitterScreen),
  comparisons: lazyScreen(
    async () => (await import('@/screens/compare/CompareScreen')).CompareScreen,
  ),
};

export const NewDatasetScreen = lazyScreen(
  async () => (await import('@/screens/dataset/NewDatasetScreen')).NewDatasetScreen,
);

const codeOf = (screen: Screen) => {
  switch (screen.kind) {
    case 'home':
      return SECTION_SCREENS.home;
    case 'section':
      return SECTION_SCREENS[screen.key];
    case 'piece':
      return PIECE_SCREENS[screen.folder];
    case 'new-dataset':
      return NewDatasetScreen;
  }
};

// Reads all that the first screen of the page needs at the same time: its code, its project and its
// piece. Otherwise each would be asked for only when the one before has come. If something cannot
// be read now, the screen asks for it again.
export function readAhead(client: QueryClient, project: string, screen: Screen): void {
  void codeOf(screen)
    .preload()
    .catch(() => undefined);
  void client.prefetchQuery(projectQuery(project));
  if (screen.kind === 'piece')
    void client.prefetchQuery(pieceQuery(project, screen.folder, screen.name));
}

// Loads the code of all screens while the page is idle, so that none has to wait when it is first
// shown. If one cannot be loaded now, it is loaded when it is shown.
export function preloadScreens(): void {
  const screens = [
    ...Object.values(SECTION_SCREENS),
    ...Object.values(PIECE_SCREENS),
    NewDatasetScreen,
  ];
  const preload = () => screens.forEach((screen) => void screen.preload().catch(() => undefined));
  // Safari does not have requestIdleCallback
  if ('requestIdleCallback' in window) window.requestIdleCallback(preload);
  else setTimeout(preload, 1000);
}
