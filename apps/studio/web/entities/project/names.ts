// What is given, e.g. the path of a file, as a name of a piece that names of parameters can
// begin with: its last part, of letters, digits and _
export function pieceNameOf(like: string): string {
  const name = (like.split('/').pop() ?? like)
    .replace(/[^A-Za-z0-9_]/g, '_')
    .replace(/^(\d)/, '_$1');
  // The names of the parameters of a mass begin with mass
  return name === '' || name === 'mass' ? 'galaxy' : name;
}
