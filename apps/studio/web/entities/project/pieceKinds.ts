// The kinds of pieces that have a screen, by their folder and in the order of the lists, with their
// names. Params have no screen of their own: they are part of the screen of their galaxy or lens.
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

// Whether the pieces of a folder have parameters with values. The values are in the params piece
// with the same name.
export const hasValues = (folder: string): boolean => folder === 'galaxies' || folder === 'lenses';

// The names for the pieces of a folder. A folder without screens has only its own name.
export const kindOfFolder = (folder: string): Pick<PieceKind, 'one' | 'many'> =>
  hasScreen(folder) ? PIECE_KINDS[folder] : { one: folder, many: folder };

// The number of pieces of each kind, e.g. '1 observation and 4 fits'
export function pieceCountsText(pieces: { folder: string }[]): string {
  return [...new Set(pieces.map((piece) => piece.folder))]
    .map((folder) => {
      const count = pieces.filter((piece) => piece.folder === folder).length;
      const { one, many } = kindOfFolder(folder);
      return `${count} ${inSentence(count === 1 ? one : many)}`;
    })
    .join(' and ');
}
