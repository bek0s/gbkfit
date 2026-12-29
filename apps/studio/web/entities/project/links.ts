// What uses a block of a project: the blocks that name it, and those that
// name one of these (of a PSF, the observations that have it, and the fits
// of these).

// A block as the server names it (e.g. also of the folder params)
export interface Reference {
  folder: string;
  name: string;
}

const isSame = (a: Reference, b: Reference) => a.folder === b.folder && a.name === b.name;

interface Link {
  source: Reference;
  target: Reference;
}

// The blocks that name a block, by the links of the project
export const referencesTo = (links: Link[], block: Reference): Reference[] =>
  links.flatMap(({ source, target }) => (isSame(target, block) ? [source] : []));

// What uses any of some blocks (e.g. a galaxy and its params block), once
// each, by the links of the project (see the server's Project): the
// nearest first
export function usersOf(blocks: Reference[], links: Link[]): Reference[] {
  const users: Reference[] = [];
  for (let last = blocks; last.length > 0;) {
    const next: Reference[] = [];
    for (const { source, target } of links) {
      if (
        last.some((block) => isSame(block, target)) &&
        ![...users, ...next].some((block) => isSame(block, source))
      )
        next.push(source);
    }
    users.push(...next);
    last = next;
  }
  return users;
}

// Whether several of a kind are among the users of a block (a PSF of one
// observation, of one fit, is not shared)
export function areSeveral(users: Reference[]): boolean {
  return new Set(users.map((user) => user.folder)).size < users.length;
}
