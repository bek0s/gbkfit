// The kinds of the blocks of a project that have a screen, by the folder
// they are in, in the order they are listed: what one is called, and all of
// them, and the section of their overview. A block folds into its owner when
// it has no screen of its own: the parameters of a galaxy are part of the
// galaxy's screen.
import { inSentence } from '@/shared/lib/format';
import type { SectionKey } from './sections';

interface BlockKind {
  one: string;
  many: string;
  section: SectionKey;
}

export const BLOCK_KINDS = {
  datasets: { one: 'Dataset', many: 'Datasets', section: 'data' },
  observations: { one: 'Observation', many: 'Observations', section: 'observations' },
  psfs: { one: 'PSF', many: 'PSFs', section: 'observations' },
  lsfs: { one: 'LSF', many: 'LSFs', section: 'observations' },
  noise: { one: 'Noise model', many: 'Noise', section: 'observations' },
  galaxies: { one: 'Galaxy', many: 'Galaxies', section: 'galaxies' },
  lenses: { one: 'Lens', many: 'Lenses', section: 'lenses' },
  setups: { one: 'Fit', many: 'Fits', section: 'fit' },
  fitters: { one: 'Fitter', many: 'Fitters', section: 'fit' },
  comparisons: { one: 'Comparison', many: 'Comparisons', section: 'compare' },
} as const satisfies Record<string, BlockKind>;

export type BlockFolder = keyof typeof BLOCK_KINDS;

export interface Block {
  folder: BlockFolder;
  name: string;
}

export const BLOCK_FOLDERS = Object.keys(BLOCK_KINDS) as BlockFolder[];

export const isBlockFolder = (folder: string): folder is BlockFolder =>
  Object.hasOwn(BLOCK_KINDS, folder);

// Whether the blocks of a folder have values, of their parameters: with those
// of a block goes the block of params of its name
export const hasValues = (folder: string): boolean => folder === 'galaxies' || folder === 'lenses';

// What the blocks of a folder are called, as the server names it (one with no
// screens: by its own name)
export const kindOf = (folder: string): Pick<BlockKind, 'one' | 'many'> =>
  isBlockFolder(folder) ? BLOCK_KINDS[folder] : { one: folder, many: folder };

// The folders of a section: its overview lists the blocks of each, those of
// the first at first
export const foldersOf = (section: SectionKey): BlockFolder[] =>
  BLOCK_FOLDERS.filter((folder) => BLOCK_KINDS[folder].section === section);

// How many some blocks are, of each kind (e.g. '1 observation and 4 fits')
export function countsText(blocks: { folder: string }[]): string {
  return [...new Set(blocks.map((block) => block.folder))]
    .map((folder) => {
      const count = blocks.filter((block) => block.folder === folder).length;
      const { one, many } = kindOf(folder);
      return `${count} ${inSentence(count === 1 ? one : many)}`;
    })
    .join(' and ');
}
