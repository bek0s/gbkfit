// The pieces of a folder as a list shows them, one of which can be one that cannot be read.
import type { Options, Piece, UnreadablePiece } from '@/shared/api/contract';
import { failureOf, type Problem } from '@/shared/lib/problems';

/** A piece as far as it is read. */
export interface ListedPiece {
  /** Undefined: not read yet, or it cannot be, as its problems then say. */
  content: Options | undefined;
  problems: readonly Problem[];
}

const NOT_YET: ListedPiece = { content: undefined, problems: [] };

/** What is known of each piece of a folder, by its name, of the answer to all of them. */
export function listedPieces(
  pieces: readonly (Piece | UnreadablePiece)[] | undefined,
  error: Error | null,
): (name: string) => ListedPiece {
  // Why there is no answer is so of each of them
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
