import { SCREEN_FOLDERS, type ScreenFolder } from '@/entities/project/pieceKinds';

// The sections of the Studio, in the order of the rail. Every section except the home has an
// overview of all its pieces.
export const SECTIONS = {
  home: 'Home',
  data: 'Datasets',
  observations: 'Observations',
  galaxies: 'Galaxies',
  lenses: 'Lenses',
  fit: 'Fits',
  compare: 'Compare',
} as const satisfies Record<string, string>;

export type SectionKey = keyof typeof SECTIONS;

export const SECTION_KEYS = Object.keys(SECTIONS) as SectionKey[];

export const isSection = (key: string): key is SectionKey => Object.hasOwn(SECTIONS, key);

/** The section for the pieces of each folder. */
export const SECTION_OF: Record<ScreenFolder, SectionKey> = {
  datasets: 'data',
  observations: 'observations',
  psfs: 'observations',
  lsfs: 'observations',
  noise: 'observations',
  galaxies: 'galaxies',
  lenses: 'lenses',
  setups: 'fit',
  fitters: 'fit',
  comparisons: 'compare',
};

/** The folders of a section. The overview of the section starts with the first one. */
export const foldersOf = (section: SectionKey): ScreenFolder[] =>
  SCREEN_FOLDERS.filter((folder) => SECTION_OF[folder] === section);
