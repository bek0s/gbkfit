// The icons of the sections, for the rail, and of the kinds of pieces, for menus and lists with
// several kinds.
import type { ReactNode } from 'react';
import type { SectionKey } from '@/entities/location/sections';
import type { ScreenFolder } from '@/entities/project/pieceKinds';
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

export const PIECE_ICONS: Record<ScreenFolder, ReactNode> = {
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
