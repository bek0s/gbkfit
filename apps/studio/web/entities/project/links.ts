// The pieces that use a piece, directly or through other pieces. A PSF, for example, is used by
// observations, and through them by fits.

// A piece as the server names it. It can also be a piece of a folder without a screen, e.g. params.
export interface Reference {
  folder: string;
  name: string;
}

const isSame = (a: Reference, b: Reference) => a.folder === b.folder && a.name === b.name;

interface Link {
  source: Reference;
  target: Reference;
}

// The pieces that name a piece
export const referencesTo = (links: Link[], piece: Reference): Reference[] =>
  links.flatMap(({ source, target }) => (isSame(target, piece) ? [source] : []));

// The pieces that use one of the given pieces, e.g. a galaxy or its params piece. Each is listed
// once, and those that name a given piece directly come first. `links` are the links of the project
// (see the server's Project).
export function usersOf(pieces: Reference[], links: Link[]): Reference[] {
  const users: Reference[] = [];
  for (let last = pieces; last.length > 0;) {
    const next: Reference[] = [];
    for (const { source, target } of links) {
      if (
        last.some((piece) => isSame(piece, target)) &&
        ![...users, ...next].some((piece) => isSame(piece, source))
      )
        next.push(source);
    }
    users.push(...next);
    last = next;
  }
  return users;
}

// Whether a piece has at least two users of the same kind. A PSF that is used by one observation
// and through it by one fit is not shared.
export function areSeveral(users: Reference[]): boolean {
  return new Set(users.map((user) => user.folder)).size < users.length;
}
