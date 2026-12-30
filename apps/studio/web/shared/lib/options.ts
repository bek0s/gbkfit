// The options of a configuration as plain data.

export type Options = Record<string, unknown>;

// Whether a value is a mapping of options, i.e. an object that is neither null nor an array
export function isObject(value: unknown): value is Options {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

// The options in a value that is a list of options, a single item, or nothing
export function asList(value: unknown): Options[] {
  if (Array.isArray(value)) return value.filter(isObject);
  return isObject(value) ? [value] : [];
}

// The options under a key; an empty object if the key holds no options
export function objectAt(options: Options, key: string): Options {
  const value = options[key];
  return isObject(value) ? value : {};
}

// The text under a key; null if the key holds no text
export function textAt(options: Options, key: string): string | null {
  const value = options[key];
  return typeof value === 'string' ? value : null;
}

// The two numbers of an option that is given as a pair or as one number for both, e.g. the size of
// an observation as [64, 48] or 64. A number that is not given is 1.
export function pairOf(value: unknown): [number, number] {
  const [a, b] = Array.isArray(value) ? value : [value, value];
  return [Number(a) || 1, Number(b ?? a) || 1];
}

// How many of the keys have a value in the options
export function givenCount(options: Options, keys: string[]): number {
  return keys.filter((key) => options[key] != null).length;
}

// A copy of the options in which one key has a new value, or is removed if the value is undefined
export function withKey(options: Options, key: string, value: unknown): Options {
  if (value !== undefined) return { ...options, [key]: value };
  const { [key]: _, ...rest } = options;
  return rest;
}

// The place of a value within options: the keys and indices that lead to the value, e.g.
// ['components', 0, 'vptraits', 1]. Several options of the library, e.g. components and ptraits,
// take a single item or a list of items. A path sees a single item as a list of one.
export type Path = (string | number)[];

// The value of an option that takes a single item or a list: undefined for no items, the item
// itself for one item, and the list for more
export function asOneOrList<T>(items: T[]): T | T[] | undefined {
  return items.length === 0 ? undefined : items.length === 1 ? items[0] : items;
}

// The value at a path; undefined if there is no value. If the options have a single item where the
// path has an index, index 0 is that item, as in the library.
export function getAt(options: unknown, path: Path): unknown {
  let value = options;
  for (const key of path) {
    if (typeof key === 'number') {
      if (Array.isArray(value)) value = value[key];
      else value = key === 0 && isObject(value) ? value : undefined;
    } else value = isObject(value) ? value[key] : undefined;
    if (value === undefined) return undefined;
  }
  return value;
}

// A copy of the options in which the value at a path is replaced, or removed if the new value is
// undefined. If the last item of a list is removed, the option goes too. If the options have a
// single item where the path has an index, the item stays single until a second one is added.
export function setAt(options: Options, path: Path, value: unknown): Options {
  return setIn(options, path, value) as Options;
}

function setIn(node: unknown, path: Path, value: unknown): unknown {
  if (path.length === 0) return value;
  const [key, ...rest] = path;
  if (typeof key === 'number') {
    const list = Array.isArray(node) ? [...node] : node === undefined ? [] : [node];
    const next = setIn(list[key], rest, value);
    if (next === undefined) list.splice(key, 1);
    else list[key] = next;
    return Array.isArray(node) ? (list.length ? list : undefined) : asOneOrList(list);
  }
  const copy: Options = isObject(node) ? { ...node } : {};
  const next = setIn(copy[key], rest, value);
  if (next === undefined) delete copy[key];
  else copy[key] = next;
  return copy;
}

// Whether a path begins with all the keys of another path
export function startsWith(path: Path, start: Path): boolean {
  return start.length <= path.length && start.every((key, i) => path[i] === key);
}
