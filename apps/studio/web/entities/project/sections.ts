// The sections of the Studio, as its rail shows them: the home of the
// project; the blocks it is built of, the data side first (datasets, the
// observations of them) and then the models (galaxies, lenses); the fits of
// the ones to the others; and the comparisons of the fits. Each but home has
// an overview, the screen of all its blocks (see blockKinds.ts).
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
