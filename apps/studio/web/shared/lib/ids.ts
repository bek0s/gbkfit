/** An identifier that nothing else has. */
export function newId(): string {
  // crypto.randomUUID cannot be used: browsers only have it on pages from this computer or over
  // https
  const numbers = crypto.getRandomValues(new Uint32Array(4));
  return Array.from(numbers, (number) => number.toString(36)).join('');
}
