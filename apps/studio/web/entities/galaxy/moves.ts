// How edits of the options of a galaxy move the owners of its parameters. An owner is the path of
// an option (see OwnerMap).
import type { OwnerMap } from '@/entities/parameter/transition';
import { startsWith, type Path } from '@/shared/lib/options';

// Moves nothing. An edit such as the renaming of a component still changes the names of parameters.
export const unmoved: OwnerMap = (owner) => owner;

// For an item that is removed from a list. The items after it move one place back.
export function removedFrom(list: Path, index: number): OwnerMap {
  return movedIn(list, (at) => (at === index ? null : at > index ? at - 1 : at));
}

// For an item that is inserted into a list. The items from there on move one place forward.
export function insertedAt(list: Path, index: number): OwnerMap {
  return movedIn(list, (at) => (at >= index ? at + 1 : at));
}

function movedIn(list: Path, placeOf: (at: number) => number | null): OwnerMap {
  return (owner) => {
    const at = owner[list.length];
    if (!startsWith(owner, list) || typeof at !== 'number') return owner;
    const place = placeOf(at);
    return place === null ? null : owner.with(list.length, place);
  };
}

// Several edits, one after the other; null if there are none
export function inTurn(moves: OwnerMap[]): OwnerMap | null {
  if (moves.length === 0) return null;
  return (owner) =>
    moves.reduce<Path | null>((path, move) => (path === null ? null : move(path)), owner);
}
