// The pieces of a folder, as a list shows them. Some of them may be unreadable.
import type { Options, Piece, UnreadablePiece } from '@/shared/api/contract';
import { failureOf, type Problem } from '@/shared/lib/problems';

/** A piece in a list, as far as it is known. */
export interface ListedPiece {
  /** undefined until the piece is read, and if it cannot be read. The problems then say why. */
  content: Options | undefined;
  problems: readonly Problem[];
}

const NOT_YET: ListedPiece = { content: undefined, problems: [] };

/**
 * The function that gives a listed piece by its name, from the server's answer for the whole
 * folder.
 */
export function listedPieces(
  pieces: readonly (Piece | UnreadablePiece)[] | undefined,
  error: Error | null,
): (name: string) => ListedPiece {
  // If there is no answer, every piece has the same error
  const unknown = error ? { content: undefined, problems: [failureOf(error)] } : NOT_YET;
  const known = new Map(
    pieces?.map((piece): [string, ListedPiece] => [
      piece.name,
      'content' in piece
        ? { content: piece.content, problems: [] }
        : { content: undefined, problems: piece.problems },
    ]),
  );
  return (name) => known.get(name) ?? unknown;
}
