// What uses a block of a project: the blocks that name it, and those that
// name one of these (of a PSF, the observations that have it, and the fits
// of these).

// A block as the server names it (e.g. also of the folder params)
export interface Reference {
  folder: string;
  name: string;
}

const isSame = (a: Reference, b: Reference) => a.folder === b.folder && a.name === b.name;

// What uses any of some blocks (e.g. a galaxy and its params block), once
// each, by the links of the project (see the server's ProjectInfo): the
// nearest first
export function usersOf(
  blocks: Reference[],
  links: { source: Reference; target: Reference }[],
): Reference[] {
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
