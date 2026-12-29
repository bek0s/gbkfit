// The screens of the stage: the overview of each section, and the screen of
// the blocks of each folder; and that of a dataset being added. The code of
// each is read apart from the page (see lazyScreen).
import type { BlockFolder } from '@/entities/project/blockKinds';
import type { SectionKey } from '@/entities/project/sections';
import { lazyScreen, type LazyScreen } from './lazyScreen';

const readDatasets = () => import('@/screens/dataset/DatasetScreen');
const readResponses = () => import('@/screens/response/ResponseScreen');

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
  fit: lazyScreen(async () => (await import('@/screens/fit/FitsOverview')).FitsOverview),
  compare: lazyScreen(
    async () => (await import('@/screens/compare/CompareOverview')).CompareOverview,
  ),
};

export const BLOCK_SCREENS: Record<BlockFolder, LazyScreen<{ name: string }>> = {
  datasets: lazyScreen(async () => (await readDatasets()).Dataset),
  observations: lazyScreen(
    async () => (await import('@/screens/observation/ObservationScreen')).ObservationScreen,
  ),
  psfs: lazyScreen(async () => (await readResponses()).PsfScreen),
  lsfs: lazyScreen(async () => (await readResponses()).LsfScreen),
  noise: lazyScreen(async () => (await import('@/screens/noise/NoiseScreen')).NoiseScreen),
  galaxies: lazyScreen(async () => (await import('@/screens/galaxy/GalaxyScreen')).GalaxyScreen),
  lenses: lazyScreen(async () => (await import('@/screens/lens/LensScreen')).LensScreen),
  setups: lazyScreen(async () => (await import('@/screens/fit/FitScreen')).FitScreen),
  fitters: lazyScreen(async () => (await import('@/screens/fitter/FitterScreen')).FitterScreen),
  comparisons: lazyScreen(
    async () => (await import('@/screens/compare/CompareScreen')).CompareScreen,
  ),
};

export const NewDatasetScreen = lazyScreen(async () => (await readDatasets()).NewDataset);

// Read them all while the page is idle, so that none is waited for as it is
// first shown (one that cannot be read now is, as it is shown)
export function preloadScreens(): void {
  const screens = [
    ...Object.values(SECTION_SCREENS),
    ...Object.values(BLOCK_SCREENS),
    NewDatasetScreen,
  ];
  const preload = () => screens.forEach((screen) => void screen.preload().catch(() => undefined));
  // (Safari has no such callback)
  if ('requestIdleCallback' in window) window.requestIdleCallback(preload);
  else setTimeout(preload, 1000);
}
