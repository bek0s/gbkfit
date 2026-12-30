// The options of a lens, for its own screen and for the screens of the fits.
import { asList, type Options } from '@/shared/lib/options';

// The pieces of a lens, in their order
export function piecesOf(lens: Options): Options[] {
  return asList(lens.pieces);
}

// The name of a piece. The default is the name of its type.
export function pieceName(piece: Options): string {
  return String(piece.name ?? piece.type);
}
