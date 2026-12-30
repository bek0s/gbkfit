// The icons of the sections (of the rail) and of the blocks of each
// folder (of the menus and lists that mix them).
import type { ReactNode } from 'react';
import type { SectionKey } from '@/entities/location/sections';
import type { BlockFolder } from '@/entities/project/blockKinds';
import {
  CompareIcon,
  DataIcon,
  FitIcon,
  FitterIcon,
  HomeIcon,
  LensIcon,
  LsfIcon,
  ModelIcon,
  NoiseIcon,
  ObservationIcon,
  PsfIcon,
} from '@/shared/ui/icons/icons';

export const SECTION_ICONS: Record<SectionKey, ReactNode> = {
  home: <HomeIcon />,
  data: <DataIcon />,
  observations: <ObservationIcon />,
  galaxies: <ModelIcon />,
  lenses: <LensIcon />,
  fit: <FitIcon />,
  compare: <CompareIcon />,
};

export const BLOCK_ICONS: Record<BlockFolder, ReactNode> = {
  datasets: <DataIcon />,
  observations: <ObservationIcon />,
  psfs: <PsfIcon />,
  lsfs: <LsfIcon />,
  noise: <NoiseIcon />,
  galaxies: <ModelIcon />,
  lenses: <LensIcon />,
  setups: <FitIcon />,
  fitters: <FitterIcon />,
  comparisons: <CompareIcon />,
};
