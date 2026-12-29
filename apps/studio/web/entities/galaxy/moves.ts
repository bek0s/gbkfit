// Where edits of the options of a galaxy move what owns its parameters: maps
// of the paths of its options (see OwnerMap).
import { startsWith, type Path } from '@/entities/library/schema';
import type { OwnerMap } from '@/entities/parameter/transition';

// Every path as it is: an edit that moves nothing, but can rename the
// parameters (e.g. a component renamed)
export const inPlace: OwnerMap = (owner) => owner;

// An item of a list removed: it is gone, and those after it are one place back
export function removedFrom(list: Path, index: number): OwnerMap {
  return movedIn(list, (at) => (at === index ? null : at > index ? at - 1 : at));
}

// An item of a list added at an index: those from there on are one place on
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

// Several edits, in turn (null: there is none)
export function inTurn(moves: OwnerMap[]): OwnerMap | null {
  if (moves.length === 0) return null;
  return (owner) =>
    moves.reduce<Path | null>((path, move) => (path === null ? null : move(path)), owner);
}
