// A name of a base that is not one of those taken: the base, or with the first number after
// it that is free, from 2, after a _ if it ends with a digit, as lvhis014_2 is no
// lvhis0142
export function freeName(base: string, taken: Iterable<unknown>): string {
  const names = new Set(taken);
  const numbered = /\d$/.test(base) ? `${base}_` : base;
  let name = base;
  for (let i = 2; names.has(name); i++) name = `${numbered}${i}`;
  return name;
}
