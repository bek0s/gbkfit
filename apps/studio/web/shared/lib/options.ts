// The options of a configuration as plain data.

export type Options = Record<string, unknown>;

// A mapping of options: an object that is not null or an array.
export function isObject(value: unknown): value is Options {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

// A value as a list of options: a list, one item, or none
export function asList(value: unknown): Options[] {
  if (Array.isArray(value)) return value.filter(isObject);
  return isObject(value) ? [value] : [];
}

// An option as an object of options (none: an empty one), and as a text (null: it is none)
export function objectAt(options: Options, key: string): Options {
  const value = options[key];
  return isObject(value) ? value : {};
}

export function textAt(options: Options, key: string): string | null {
  const value = options[key];
  return typeof value === 'string' ? value : null;
}

// The two numbers of an option of a pair given as one or two (e.g. the
// size of an observation: 64 or [64, 48]; 1 for one not given)
export function pairOf(value: unknown): [number, number] {
  const [a, b] = Array.isArray(value) ? value : [value, value];
  return [Number(a) || 1, Number(b ?? a) || 1];
}

// The number of the options of keys that are given
export function givenCount(options: Options, keys: string[]): number {
  return keys.filter((key) => options[key] != null).length;
}

// Options with an option set, or removed (undefined)
export function withKey(options: Options, key: string, value: unknown): Options {
  if (value !== undefined) return { ...options, [key]: value };
  const { [key]: _, ...rest } = options;
  return rest;
}

// Options are read and changed by paths of keys and indices (e.g.
// ['components', 0, 'vptraits', 1]), each change a copy. Several options
// of the library are one item or a list of them (e.g. components,
// ptraits, the lines of a light): read as lists, and written back as one
// item when one is left.
export type Path = (string | number)[];

// Items as an option that is one item or a list: none (undefined), the
// one, or the list
export function asOneOrList<T>(items: T[]): T | T[] | undefined {
  return items.length === 0 ? undefined : items.length === 1 ? items[0] : items;
}

// The value at a path (undefined if there is none). An index into one item
// (not a list) reads that item at 0, as the library reads it.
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

// Options with the value at a path replaced (undefined: removed); the rest
// as it is. An item removed from a list leaves the others in their order
// (and none: the option removed). An index into one item (not a list) is
// into that item at 0, which stays one item until a second is added.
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

// Whether a path starts with another
export function startsWith(path: Path, start: Path): boolean {
  return start.length <= path.length && start.every((key, i) => path[i] === key);
}
