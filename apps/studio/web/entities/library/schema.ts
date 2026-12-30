// The JSON Schema of the configurations of GBKFIT (see the server's
// /library, written from the signatures of the library) as the Studio
// reads it: its nodes (their references followed), the families and
// their members (each of a type: its title, what it is, what a new one
// starts with), the options of a member, the choices and bounds of an
// option. The forms made from it are in features/options.

import type { ValidRange } from '@/shared/api/contract';
import { isObject, type Options } from '@/shared/lib/options';
import { isValid } from '@/shared/lib/values';

export type Schema = { [key: string]: unknown };
export type Defs = Record<string, Schema>;

// A type of a family, as a menu offers it
export interface TypeChoice {
  value: string;
  label: string;
  description?: string;
}

// A node of the schema, its references followed
export function resolveRef(node: Schema, defs: Defs): Schema {
  const ref = node.$ref;
  if (typeof ref === 'string' && ref.startsWith('#/$defs/'))
    return resolveRef(defs[ref.slice(8)] ?? {}, defs);
  return node;
}

// The members of a family: the objects of its choice (oneOf, nested),
// each of a type (its const) and with the title of its type, in the order
// of the schema
export function membersOf(node: Schema, defs: Defs): Schema[] {
  const resolved = resolveRef(node, defs);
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
// (<family>.<type>). Found once in each schema: every row of a form asks.
function familyMembers(defs: Defs, family: string): readonly Schema[] {
  const known = FAMILIES.get(defs) ?? new Map<string, readonly Schema[]>();
  FAMILIES.set(defs, known);
  const names = defs[family]
    ? [family]
    : Object.keys(defs).filter((name) => name.startsWith(`${family}.`));
  const members = known.get(family) ?? names.flatMap((name) => membersOf(defs[name], defs));
  known.set(family, members);
  return members;
}

const FAMILIES = new WeakMap<Defs, Map<string, readonly Schema[]>>();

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
  // Each type once: a family can have two members of one, e.g. of options or
  // of a file
  const types = new Map<string, TypeChoice>();
  for (const m of familyMembers(defs, family)) {
    const type = typeOf(m)!;
    if (types.has(type) || (only && !only.includes(type))) continue;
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

// Whether a member has an option
export function hasOption(member: Schema | undefined, key: string): boolean {
  return key in propertiesOf(member);
}

// The forms of a schema node (but null), resolved
export function formsOfNode(node: Schema, defs: Defs): Schema[] {
  const forms = Array.isArray(node.anyOf) ? (node.anyOf as Schema[]) : [node];
  return forms.map((form) => resolveRef(form, defs)).filter((form) => form.type !== 'null');
}

// The title of an option (the library's, else its key), and what it is,
// for its tooltip: its description, and its key in the configuration
export function optionTitle(node: Schema | undefined, key: string): string {
  return typeof node?.title === 'string' ? node.title : key.replaceAll('_', ' ');
}

export function optionAbout(node: { description?: unknown } | undefined, key: string): string {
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

// The range of a number, as its schema bounds it
export function rangeOfNumber(node: Schema): ValidRange {
  const bound = (key: string) => (typeof node[key] === 'number' ? node[key] : null);
  return {
    min: bound('exclusiveMinimum') ?? bound('minimum'),
    max: bound('exclusiveMaximum') ?? bound('maximum'),
    is_min_exclusive: bound('exclusiveMinimum') !== null,
    is_max_exclusive: bound('exclusiveMaximum') !== null,
  };
}

// Whether a number is one that an option takes, of any of its forms given
export const withinBounds = (value: number, forms: Schema[]) =>
  forms.some(
    (form) =>
      (form.type !== 'integer' || Number.isInteger(value)) &&
      isValid(value, { valid_range: rangeOfNumber(form) }),
  );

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

// The first of the items that a count is the highest of
const firstOfMost = <T>(items: T[], count: (item: T) => number): T | undefined =>
  items.reduce<T | undefined>(
    (most, item) => (most === undefined || count(item) > count(most) ? item : most),
    undefined,
  );

// The form of a member of a family (e.g. a Gaussian PSF by its dispersion,
// or by the axes of a beam) that options are of: of the forms of their
// type whose required options they have, the one that requires the most
// (e.g. a noise of an error map, not that of an RMS, which can take an
// error too but requires nothing), else the one that takes the most of
// them; and the forms of their type
export function formsOf(
  defs: Defs,
  family: string,
  options: Options,
): { form: Schema | undefined; forms: Schema[] } {
  const forms = familyMembers(defs, family).filter((m) => typeOf(m) === options.type);
  const whole = forms.filter((form) => requiredOf(form).every((key) => key in options));
  const taken = (form: Schema) => Object.keys(options).filter((key) => key in propertiesOf(form));
  const form =
    firstOfMost(whole, (form) => requiredOf(form).length) ??
    firstOfMost(forms, (form) => taken(form).length);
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
