/** A new name for something, that nothing else has. */
export function newId(): string {
  // (crypto.randomUUID is only there on a page of this computer, or of https)
  const numbers = crypto.getRandomValues(new Uint32Array(4));
  return Array.from(numbers, (number) => number.toString(36)).join('');
}
