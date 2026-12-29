// The sections of the Studio, as its rail shows them: the home of the
// project; the blocks it is built of, the data side first (datasets, the
// observations of them) and then the models (galaxies, lenses), each a
// list of groups of one folder each; the fits of the ones to the others;
// and the comparisons of the fits. Each but home has an overview, the
// screen of all its blocks. A block folds into its owner when it has no
// screen of its own: the parameters of a galaxy are part of the galaxy's
// screen.
import { inSentence } from '../components/format';
import type { Screen } from './navigation';

export type SectionKey =
  'home' | 'data' | 'galaxies' | 'lenses' | 'observations' | 'compare' | 'fit';

interface Group {
  folder: string;
  // The name of the group, and what one of its blocks is
  title: string;
  kind: string;
}

export interface Section {
  key: SectionKey;
  title: string;
  groups: Group[];
}

export const SECTIONS: Section[] = [
  { key: 'home', title: 'Home', groups: [] },
  {
    key: 'data',
    title: 'Datasets',
    groups: [{ folder: 'datasets', title: 'Datasets', kind: 'Dataset' }],
  },
  {
    key: 'observations',
    title: 'Observations',
    groups: [
      { folder: 'observations', title: 'Observations', kind: 'Observation' },
      { folder: 'psfs', title: 'PSFs', kind: 'PSF' },
      { folder: 'lsfs', title: 'LSFs', kind: 'LSF' },
      { folder: 'noise', title: 'Noise', kind: 'Noise model' },
    ],
  },
  {
    key: 'galaxies',
    title: 'Galaxies',
    groups: [{ folder: 'galaxies', title: 'Galaxies', kind: 'Galaxy' }],
  },
  { key: 'lenses', title: 'Lenses', groups: [{ folder: 'lenses', title: 'Lenses', kind: 'Lens' }] },
  {
    key: 'fit',
    title: 'Fits',
    groups: [
      { folder: 'setups', title: 'Fits', kind: 'Fit' },
      { folder: 'fitters', title: 'Fitters', kind: 'Fitter' },
    ],
  },
  {
    key: 'compare',
    title: 'Compare',
    groups: [{ folder: 'comparisons', title: 'Comparisons', kind: 'Comparison' }],
  },
];

// The kinds of the blocks of the folders that no list shows
const OTHER_KINDS: Record<string, string> = { params: 'Parameters' };

export function sectionNamed(key: SectionKey): Section {
  return SECTIONS.find((section) => section.key === key)!;
}

// The section of the blocks of a folder (the galaxies, for the parameters
// of a galaxy)
export function sectionOfFolder(folder: string): SectionKey {
  if (folder === 'params') return 'galaxies';
  return (
    SECTIONS.find((section) => section.groups.some((group) => group.folder === folder))?.key ??
    'home'
  );
}

// The section of a screen
export function sectionOf(screen: Screen): SectionKey {
  switch (screen.kind) {
    case 'home':
      return 'home';
    case 'section':
      return screen.key;
    case 'block':
      return sectionOfFolder(screen.folder);
    case 'new-dataset':
      return 'data';
  }
}

// The group of the blocks of a folder, if a section has one
export function groupOf(folder: string): Group | undefined {
  return SECTIONS.flatMap((section) => section.groups).find((group) => group.folder === folder);
}

// What a block of a folder is (e.g. 'Galaxy')
export function kindOf(folder: string): string {
  return groupOf(folder)?.kind ?? OTHER_KINDS[folder] ?? folder;
}

// How many some blocks are, of each kind (e.g. '1 observation and 4 fits')
export function countsText(blocks: { folder: string }[]): string {
  return [...new Set(blocks.map((block) => block.folder))]
    .map((folder) => {
      const count = blocks.filter((block) => block.folder === folder).length;
      return `${count} ${inSentence(count === 1 ? kindOf(folder) : (groupOf(folder)?.title ?? folder))}`;
    })
    .join(' and ');
}
