// Make a name for a piece from another text, e.g. the path of a file. Only the last part of the
// path is used, with letters, digits and _, because the names of parameters can begin with the name
// of a piece.
export function pieceNameOf(like: string): string {
  const name = (like.split('/').pop() ?? like)
    .replace(/[^A-Za-z0-9_]/g, '_')
    .replace(/^(\d)/, '_$1');
  // The names of the parameters of a mass begin with mass
  return name === '' || name === 'mass' ? 'galaxy' : name;
}
