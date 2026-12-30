// The kinds of the pieces of a project that have a screen, by the folder
// they are in, in the order they are listed: what one is called, and all of
// them. A piece folds into its owner when
// it has no screen of its own: the parameters of a galaxy are part of the
// galaxy's screen.
import { inSentence } from '@/shared/lib/format';

interface PieceKind {
  one: string;
  many: string;
}

export const PIECE_KINDS = {
  datasets: { one: 'Dataset', many: 'Datasets' },
  observations: { one: 'Observation', many: 'Observations' },
  psfs: { one: 'PSF', many: 'PSFs' },
  lsfs: { one: 'LSF', many: 'LSFs' },
  noise: { one: 'Noise model', many: 'Noise' },
  galaxies: { one: 'Galaxy', many: 'Galaxies' },
  lenses: { one: 'Lens', many: 'Lenses' },
  setups: { one: 'Fit', many: 'Fits' },
  fitters: { one: 'Fitter', many: 'Fitters' },
  comparisons: { one: 'Comparison', many: 'Comparisons' },
} as const satisfies Record<string, PieceKind>;

export type ScreenFolder = keyof typeof PIECE_KINDS;

export interface PieceId {
  folder: ScreenFolder;
  name: string;
}

export const SCREEN_FOLDERS = Object.keys(PIECE_KINDS) as ScreenFolder[];

export const hasScreen = (folder: string): folder is ScreenFolder =>
  Object.hasOwn(PIECE_KINDS, folder);

// Whether the pieces of a folder have values, of their parameters: with those
// of a piece goes the piece of params of its name
export const hasValues = (folder: string): boolean => folder === 'galaxies' || folder === 'lenses';

// What the pieces of a folder are called, as the server names it (one with no
// screens: by its own name)
export const kindOfFolder = (folder: string): Pick<PieceKind, 'one' | 'many'> =>
  hasScreen(folder) ? PIECE_KINDS[folder] : { one: folder, many: folder };

// How many some pieces are, of each kind (e.g. '1 observation and 4 fits')
export function pieceCountsText(pieces: { folder: string }[]): string {
  return [...new Set(pieces.map((piece) => piece.folder))]
    .map((folder) => {
      const count = pieces.filter((piece) => piece.folder === folder).length;
      const { one, many } = kindOfFolder(folder);
      return `${count} ${inSentence(count === 1 ? one : many)}`;
    })
    .join(' and ');
}
