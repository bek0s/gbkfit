import { SCREEN_FOLDERS, type ScreenFolder } from '@/entities/project/pieceKinds';

// The sections of the Studio, as its rail shows them: the home of the
// project; the pieces it is built of, the data side first (datasets, the
// observations of them) and then the models (galaxies, lenses); the fits of
// the ones to the others; and the comparisons of the fits. Each but home has
// an overview, the screen of all its pieces.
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

/** The section of the pieces of each folder. */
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

/** The folders of a section: its overview lists the pieces of each, those of the first at first. */
export const foldersOf = (section: SectionKey): ScreenFolder[] =>
  SCREEN_FOLDERS.filter((folder) => SECTION_OF[folder] === section);
