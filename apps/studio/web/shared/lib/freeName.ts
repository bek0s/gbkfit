// A name that is not taken yet. If the base itself is taken, a number is added to it, the first
// free one from 2. A base that ends with a digit gets a _ before the number, so that the next name
// after lvhis014 is lvhis014_2 and not lvhis0142.
export function freeName(base: string, taken: Iterable<unknown>): string {
  const names = new Set(taken);
  const numbered = /\d$/.test(base) ? `${base}_` : base;
  let name = base;
  for (let i = 2; names.has(name); i++) name = `${numbered}${i}`;
  return name;
}
