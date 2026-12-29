// The screens of the stage: the overview of each section, and the screen of
// the blocks of each folder.
import type { ComponentType } from 'react';
import type { BlockFolder } from '@/entities/project/blockKinds';
import type { SectionKey } from '@/entities/project/sections';
import { CompareOverview } from '@/screens/compare/CompareOverview';
import { CompareScreen } from '@/screens/compare/CompareScreen';
import { Dataset } from '@/screens/dataset/DatasetScreen';
import { DatasetsOverview } from '@/screens/dataset/DatasetsOverview';
import { FitScreen } from '@/screens/fit/FitScreen';
import { FitsOverview } from '@/screens/fit/FitsOverview';
import { FitterScreen } from '@/screens/fitter/FitterScreen';
import { GalaxiesOverview } from '@/screens/galaxy/GalaxiesOverview';
import { GalaxyScreen } from '@/screens/galaxy/GalaxyScreen';
import { Home } from '@/screens/home/Home';
import { LensesOverview } from '@/screens/lens/LensesOverview';
import { LensScreen } from '@/screens/lens/LensScreen';
import { NoiseScreen } from '@/screens/noise/NoiseScreen';
import { ObservationScreen } from '@/screens/observation/ObservationScreen';
import { ObservationsOverview } from '@/screens/observation/ObservationsOverview';
import { ResponseScreen } from '@/screens/response/ResponseScreen';

export const SECTION_SCREENS: Record<SectionKey, ComponentType> = {
  home: Home,
  data: DatasetsOverview,
  observations: ObservationsOverview,
  galaxies: GalaxiesOverview,
  lenses: LensesOverview,
  fit: FitsOverview,
  compare: CompareOverview,
};

export const BLOCK_SCREENS: Record<BlockFolder, ComponentType<{ name: string }>> = {
  datasets: Dataset,
  observations: ObservationScreen,
  psfs: ({ name }) => <ResponseScreen family="psf" name={name} />,
  lsfs: ({ name }) => <ResponseScreen family="lsf" name={name} />,
  noise: NoiseScreen,
  galaxies: GalaxyScreen,
  lenses: LensScreen,
  setups: FitScreen,
  fitters: FitterScreen,
  comparisons: CompareScreen,
};
