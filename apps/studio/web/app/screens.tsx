// The screens of the stage: the overview of each section, and the screen of
// the pieces of each folder; and that of a dataset being added. The code of
// each is read apart from the page (see lazyScreen).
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

// Read what the first screen of the page needs all at once: its code, the project it is of
// and its piece, each of which it would else ask for once it has the one before. (One that
// cannot be read now is asked for by the screen.)
export function readAhead(client: QueryClient, project: string, screen: Screen): void {
  void codeOf(screen)
    .preload()
    .catch(() => undefined);
  void client.prefetchQuery(projectQuery(project));
  if (screen.kind === 'piece')
    void client.prefetchQuery(pieceQuery(project, screen.folder, screen.name));
}

// Read them all while the page is idle, so that none is waited for as it is
// first shown (one that cannot be read now is, as it is shown)
export function preloadScreens(): void {
  const screens = [
    ...Object.values(SECTION_SCREENS),
    ...Object.values(PIECE_SCREENS),
    NewDatasetScreen,
  ];
  const preload = () => screens.forEach((screen) => void screen.preload().catch(() => undefined));
  // (Safari has no such callback)
  if ('requestIdleCallback' in window) window.requestIdleCallback(preload);
  else setTimeout(preload, 1000);
}
