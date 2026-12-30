// What uses a piece of a project: the pieces that name it, and those that
// name one of these (of a PSF, the observations that have it, and the fits
// of these).

// A piece as the server names it (e.g. also of the folder params)
export interface Reference {
  folder: string;
  name: string;
}

const isSame = (a: Reference, b: Reference) => a.folder === b.folder && a.name === b.name;

interface Link {
  source: Reference;
  target: Reference;
}

// The pieces that name a piece, by the links of the project
export const referencesTo = (links: Link[], piece: Reference): Reference[] =>
  links.flatMap(({ source, target }) => (isSame(target, piece) ? [source] : []));

// What uses any of some pieces (e.g. a galaxy and its params piece), once
// each, by the links of the project (see the server's Project): the
// nearest first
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

// Whether several of a kind are among the users of a piece (a PSF of one
// observation, of one fit, is not shared)
export function areSeveral(users: Reference[]): boolean {
  return new Set(users.map((user) => user.folder)).size < users.length;
}
