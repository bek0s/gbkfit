// A name like another (its last part, as names of parameters take it:
// letters, digits and _), not one of those taken: a number after it, if it
// is (after a _, if it ends with one: lvhis014_2 is no lvhis0142)
export function freeName(like: string, taken: string[]): string {
  let base =
    (like.split('/').pop() ?? like).replace(/[^A-Za-z0-9_]/g, '_').replace(/^(\d)/, '_$1') ||
    'galaxy';
  // (which the names of the parameters of a mass begin with)
  if (base === 'mass') base = 'galaxy';
  const next = /\d$/.test(base) ? `${base}_` : base;
  let name = base;
  for (let i = 2; taken.includes(name); i++) name = `${next}${i}`;
  return name;
}
