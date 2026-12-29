// The JSON Schema of the configurations of GBKFIT (see the server's
// /library, written from the signatures of the library) as the Studio
// reads it: its nodes (their references followed), the families and
// their members (each of a type: its title, what it is, what a new one
// starts with), the options of a member, the choices and bounds of an
// option; and options as plain data (see Options). The forms made from it
// are in SchemaForm, the rows of a sheet in OptionRows.

export type Schema = { [key: string]: unknown };
export type Defs = Record<string, Schema>;
export type Options = Record<string, unknown>;

// A type of a family, as a menu offers it
export interface TypeChoice {
  value: string;
  label: string;
  description?: string;
}

// A node of the schema, its references followed
export function resolve(node: Schema, defs: Defs): Schema {
  const ref = node.$ref;
  if (typeof ref === 'string' && ref.startsWith('#/$defs/'))
    return resolve(defs[ref.slice(8)] ?? {}, defs);
  return node;
}

// The members of a family: the objects of its choice (oneOf, nested),
// each of a type (its const) and with the title of its type, in the order
// of the schema
export function membersOf(node: Schema, defs: Defs): Schema[] {
  const resolved = resolve(node, defs);
  const choices = resolved.oneOf as Schema[] | undefined;
  if (!choices) return typeOf(resolved) === undefined ? [] : [resolved];
  // (the forms of a member, e.g. a beam by its axes or by a file, have its
  // title and description; their own, of their constructors, is kept as
  // form)
  // (and what a new one starts with, the example of the member; see the
  // library's start_config)
  // (a definition, e.g. of a family, titled 'PSF', gives its members none
  // of its own)
  if (Object.values(defs).includes(resolved))
    return choices.flatMap((choice) => membersOf(choice, defs));
  return choices.flatMap((choice) =>
    membersOf(choice, defs).map((member) => ({
      ...member,
      ...(resolved.title === undefined ? {} : { title: resolved.title }),
      ...(resolved.description === undefined
        ? {}
        : { description: resolved.description, form: member.description }),
      ...(resolved.examples === undefined ? {} : { examples: resolved.examples }),
    })),
  );
}

// The type of a member of a family (the const of its option type)
export function typeOf(node: Schema): string | undefined {
  const type = (node.properties as Record<string, Schema> | undefined)?.type;
  return typeof type?.const === 'string' ? type.const : undefined;
}

// The members of a family by its name: of its definition, or, of one that
// no option takes whole (e.g. the tracers, of which each kind of
// observation takes some), of the definition of each member
// (<family>.<type>)
function familyMembers(defs: Defs, family: string): Schema[] {
  if (defs[family]) return membersOf(defs[family], defs);
  return Object.keys(defs)
    .filter((name) => name.startsWith(`${family}.`))
    .flatMap((name) => membersOf(defs[name], defs));
}

// The member of a family of a type (its schema)
export function memberOf(
  defs: Defs | undefined,
  family: string,
  type: unknown,
): Schema | undefined {
  if (!defs || typeof type !== 'string') return undefined;
  return familyMembers(defs, family).find((m) => typeOf(m) === type);
}

// The types that the menus of a family have first, the common ones; the
// others follow in the order of the schema
const KERNELS = [
  'gauss',
  'moffat',
  'ggauss',
  'lorentz',
  'hanning',
  'image',
  'images',
  'profile',
  'profiles',
  'sum',
];
const COMMON_TYPES: Record<string, string[]> = { gravity: ['newton'], psf: KERNELS, lsf: KERNELS };

// The types of a family, with the title of each and what it is (the
// first sentence of its description); of those given alone, if given
// (e.g. those a cone takes)
export function typesOf(
  defs: Defs | undefined,
  family: string,
  only?: string[] | null,
): TypeChoice[] {
  if (!defs) return [];
  return typesAmong(familyMembers(defs, family), family).filter(
    (t) => !only || only.includes(t.value),
  );
}

// The types of some members of a family (see typesOf)
export function typesAmong(members: Schema[], family: string): TypeChoice[] {
  // (each type once: a family can have two members of one type, e.g. of
  // options or of a file)
  const types = new Map<string, TypeChoice>();
  for (const m of members) {
    const type = typeOf(m)!;
    if (types.has(type)) continue;
    types.set(type, {
      value: type,
      label: typeof m.title === 'string' ? m.title : type.replaceAll('_', ' '),
      description: typeof m.description === 'string' ? firstSentence(m.description) : undefined,
    });
  }
  const common = (COMMON_TYPES[family] ?? []).flatMap((type) => types.get(type) ?? []);
  return [...new Set([...common, ...types.values()])];
}

// The title of a type of a family and what it is
export function titled(
  defs: Defs | undefined,
  family: string,
  type: string,
): { label: string; description?: string } {
  return typesOf(defs, family).find((t) => t.value === type) ?? { label: type };
}

// The title of a type of a family (see titled)
export function titleOf(defs: Defs | undefined, family: string, type: string): string {
  return titled(defs, family, type).label;
}

// The first sentence of a text, without its period (not cut at e.g. or
// i.e.)
export function firstSentence(text: string): string {
  const ends = /\.(?=\s+[A-Z(]|\s*$)/g;
  for (let end = ends.exec(text); end !== null; end = ends.exec(text)) {
    const sentence = text.slice(0, end.index + 1);
    if (!ABBREVIATION.test(sentence)) return sentence.slice(0, -1).trim();
  }
  return text.trim();
}

// The abbreviations whose periods do not end a sentence (e.g. 'Epinat et
// al. (2008)', 'e.g. Voronoi bins')
const ABBREVIATION = /\b(?:e\.g|i\.e|et al|cf|vs)\.$/i;

// The options of an object of the schema (e.g. a member of a family), by
// key, and those it requires
export function propertiesOf(node: Schema | undefined): Record<string, Schema> {
  return (node?.properties as Record<string, Schema> | undefined) ?? {};
}

export function requiredOf(node: Schema | undefined): string[] {
  return (node?.required as string[] | undefined) ?? [];
}

// The title of an option (the library's, else its key), and what it is,
// for its tooltip: its description, and its key in the configuration
export function optionTitle(node: Schema | undefined, key: string): string {
  return typeof node?.title === 'string' ? node.title : key.replaceAll('_', ' ');
}

export function optionAbout(node: Schema | undefined, key: string): string {
  return typeof node?.description === 'string' ? `${node.description} (${key})` : key;
}

// The choices of a node of the schema, each with its title: those of a
// choice of constants (oneOf of {const, title}), or of an enum (titled by
// their values); null if it is not a choice
export function choicesOf(node: Schema | undefined): { value: unknown; title: string }[] | null {
  if (!node) return null;
  if (Array.isArray(node.enum))
    return (node.enum as unknown[]).map((value) => ({ value, title: String(value) }));
  const options = node.oneOf as Schema[] | undefined;
  if (!Array.isArray(options) || options.length === 0 || !options.every((o) => 'const' in o))
    return null;
  return options.map((o) => ({
    value: o.const,
    title: typeof o.title === 'string' ? o.title : String(o.const),
  }));
}

// Whether a number is one an option takes, as its schema bounds it (of
// any of its branches given)
export function withinBounds(value: number, nodes: Schema[]): boolean {
  if (!Number.isFinite(value)) return false;
  return nodes.some((n) => {
    if (n.type === 'integer' && !Number.isInteger(value)) return false;
    if (typeof n.minimum === 'number' && value < n.minimum) return false;
    if (typeof n.exclusiveMinimum === 'number' && value <= n.exclusiveMinimum) return false;
    if (typeof n.maximum === 'number' && value > n.maximum) return false;
    if (typeof n.exclusiveMaximum === 'number' && value >= n.exclusiveMaximum) return false;
    return true;
  });
}

// A form of a member among the forms of its type, by the titles of what
// sets it apart: the options it requires that not all of them do (e.g.
// 'Core scale length', 'FWHM' of a Moffat, which all give a wing slope),
// else those that the others do not have (e.g. 'RMS', of a noise that can
// be of an error map instead), else all that it requires
export function formLabel(form: Schema, forms: Schema[]): string {
  const properties = propertiesOf(form);
  const titles = (keys: string[]) =>
    keys
      .map((key) =>
        typeof properties[key]?.title === 'string' ? (properties[key].title as string) : key,
      )
      .join(', ');
  const required = (f: Schema) => requiredOf(f).filter((key) => key !== 'type');
  const own = required(form);
  const apart = own.filter((key) => !forms.every((f) => required(f).includes(key)));
  if (apart.length) return titles(apart);
  const alone = Object.keys(properties).filter(
    (key) => key !== 'type' && !forms.some((f) => f !== form && key in propertiesOf(f)),
  );
  return titles(alone) || titles(own) || 'its defaults';
}

// The form of a member of a family (e.g. a Gaussian PSF by its dispersion,
// or by the axes of a beam) that options are of: of the forms of their
// type whose required options they have, the one that requires the most
// (e.g. a noise of an error map, not that of an RMS, which can take an
// error too but requires nothing), else the first of their type; and the
// forms of their type
export function formsOf(
  defs: Defs,
  family: string,
  options: Options,
): { form: Schema | undefined; forms: Schema[] } {
  const forms = familyMembers(defs, family).filter((m) => typeOf(m) === options.type);
  const required = (m: Schema) => requiredOf(m).filter((key) => key !== 'type');
  const given = forms.filter((m) => required(m).every((key) => key in options));
  const form =
    given.reduce<Schema | undefined>(
      (most, m) => (most === undefined || required(m).length > required(most).length ? m : most),
      undefined,
    ) ?? forms[0];
  return { form, forms };
}

// The units the schema suggests of each kind (e.g. wavelength: Angstrom,
// nm, ...), of all its quantities, each once, in the order they come
export function unitKinds(defs: Defs): Record<string, string[]> {
  const kinds: Record<string, Set<string>> = {};
  const visit = (node: unknown) => {
    if (Array.isArray(node)) node.forEach(visit);
    else if (isObject(node)) {
      if (node.format === 'quantity' && isObject(node.unitKinds)) {
        for (const [kind, units] of Object.entries(node.unitKinds)) {
          if (Array.isArray(units))
            units.forEach((unit) => (kinds[kind] ??= new Set()).add(String(unit)));
        }
      }
      Object.values(node).forEach(visit);
    }
  };
  visit(defs);
  return Object.fromEntries(Object.entries(kinds).map(([kind, units]) => [kind, [...units]]));
}

// ---------------------------------------------------------------------
// Options as plain data

// A mapping of options: an object that is not null or an array.
export function isObject(value: unknown): value is Options {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

// A value as a list of options: a list, one item, or none
export function asList(value: unknown): Options[] {
  if (Array.isArray(value)) return value.filter(isObject);
  return isObject(value) ? [value] : [];
}

// Options with an option set, or removed (undefined)
export function withKey(options: Options, key: string, value: unknown): Options {
  const { [key]: _old, ...rest } = options;
  return value === undefined ? rest : { ...rest, [key]: value };
}

// A name not taken by others, of a base (base, base2, base3, ...)
export function freshName(taken: Iterable<unknown>, base: string): string {
  const names = new Set(taken);
  for (let i = 1; ; i++) {
    const name = i === 1 ? base : `${base}${i}`;
    if (!names.has(name)) return name;
  }
}

// ---------------------------------------------------------------------
// Options read and changed by paths of keys and indices (e.g.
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

// ---------------------------------------------------------------------
// New items and items of another type

// The options a new member of a family starts with but its type (its
// example, see membersOf), if any
export function startOfMember(member: Schema | undefined): Options {
  const example = (member?.examples as unknown[] | undefined)?.[0];
  if (!isObject(example)) return {};
  const { type: _, ...rest } = example;
  return rest;
}

// A new item of a type of a family: what the library starts it with (see
// startOfMember), and the options given; named apart from the names given
// (those of its list), if it must be named
export function startOf(
  defs: Defs | undefined,
  family: string,
  type: string,
  names: string[] = [],
  extra: Options = {},
): Options {
  const member = memberOf(defs, family, type);
  const start: Options = { type, ...startOfMember(member), ...extra };
  if (requiredOf(member).includes('name') && start.name === undefined)
    start.name = freshName(names, type);
  return start;
}

// An item given another type (one of the type already stays as it is): it
// keeps the options of the old that the new type has too (e.g. the zmax
// and name of a height trait), and starts those it requires that it does
// not have as the library starts them (see startOf and retypedAs)
export function retyped(
  defs: Defs | undefined,
  family: string,
  item: unknown,
  type: string,
): Options {
  if (isObject(item) && item.type === type) return item;
  const forms = defs?.[family]
    ? membersOf(defs[family], defs).filter((m) => typeOf(m) === type)
    : [];
  return forms.length === 0
    ? { type }
    : retypedAs(forms, isObject(item) ? item : {}, startOf(defs, family, type));
}

// The options of an item as it takes a type, of the forms of the type and
// of what the library starts it with: of the form whose required options
// the item all has (e.g. a Moffat PSF by its alpha), else of that which
// the start is of (e.g. one by its FWHM); its own that the form has too,
// and else, of those it requires, those of the start
export function retypedAs(forms: Schema[], old: Options, start: Options): Options {
  const needs = (form: Schema) => requiredOf(form).filter((key) => key !== 'type');
  const form =
    forms.find((m) => needs(m).length > 0 && needs(m).every((key) => key in old)) ??
    forms.find((m) => needs(m).every((key) => key in start)) ??
    forms[0];
  const begun = Object.entries(start).filter(
    ([key]) => key === 'type' || needs(form).includes(key),
  );
  const kept = Object.entries(old).filter(([key]) => key !== 'type' && key in propertiesOf(form));
  return { ...Object.fromEntries(begun), ...Object.fromEntries(kept) };
}

// The options of a member that a form shows, without those the screen
// sets otherwise (e.g. the type, the name and the direction of a trait,
// the parts of a component): its schema, and whether it has any
export function restOf(
  defs: Defs | undefined,
  member: Schema | undefined,
  without: Set<string>,
): Schema | null {
  if (!defs || !member) return null;
  const resolved = resolve(member, defs);
  const properties = propertiesOf(resolved);
  const required = requiredOf(resolved);
  const kept = Object.entries(properties).filter(([key]) => !without.has(key) && key !== 'type');
  if (kept.length === 0) return null;
  return {
    ...resolved,
    properties: Object.fromEntries(kept),
    required: required.filter((key) => !without.has(key)),
  };
}
