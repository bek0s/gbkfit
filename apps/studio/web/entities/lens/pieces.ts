// The options of a lens, as its screen and those of the fits read them.
import { asList, type Options } from '@/entities/library/schema';

// The pieces of a lens, in their order
export function piecesOf(lens: Options): Options[] {
  return asList(lens.pieces);
}

// The name of a piece (by default, that of its type)
export function pieceName(piece: Options): string {
  return String(piece.name ?? piece.type);
}
