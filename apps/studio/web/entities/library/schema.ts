// Reads the JSON Schema of the configurations of GBKFIT (see the server's /library). In the schema
// a family, e.g. the PSFs, is a choice of members, and each member has a type. A type can have
// several members, which are its forms, e.g. a PSF that is given by its FWHM or by its dispersion.
// The forms on the screen are made in features/options.

import type { ValidRange } from '@/shared/api/contract';
import { isObject, type Options } from '@/shared/lib/options';
import { isValid } from '@/shared/lib/values';

export type Schema = { [key: string]: unknown };
export type Defs = Record<string, Schema>;

// A type of a family, as an entry of a menu
export interface TypeChoice {
  value: string;
  label: string;
  description?: string;
}

// A node of the schema. If the node is a reference, the node that it refers to is returned.
export function resolveRef(node: Schema, defs: Defs): Schema {
  const ref = node.$ref;
  if (typeof ref === 'string' && ref.startsWith('#/$defs/'))
    return resolveRef(defs[ref.slice(8)] ?? {}, defs);
  return node;
}

// The members of a family, in the order of the schema. The choices of a family (oneOf) can be
// nested. Each member has a type (the const of its option type).
export function membersOf(node: Schema, defs: Defs): Schema[] {
  const resolved = resolveRef(node, defs);
  const choices = resolved.oneOf as Schema[] | undefined;
  if (!choices) return typeOf(resolved) === undefined ? [] : [resolved];
  // A choice within a family holds the forms of one member, e.g. a beam that is given by its axes
  // or by a file. The title, the description and the example belong to the choice, so each form
  // gets them from there. The form's own description is kept as `form`. A whole definition, e.g.
  // the family titled 'PSF', does not give its title to its members.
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

// The type of a member, i.e. the const of its option type; undefined if it has none
export function typeOf(node: Schema): string | undefined {
  const type = (node.properties as Record<string, Schema> | undefined)?.type;
  return typeof type?.const === 'string' ? type.const : undefined;
}

// The members of a family by the name of the family. Some families have no definition of their own,
// because no option takes the whole family, e.g. the tracers. Then the definitions named
// <family>.<type> are used. The result is kept for each schema, as every row of a form asks for it.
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

// The schema of a member of a family, by its type
export function memberOf(
  defs: Defs | undefined,
  family: string,
  type: unknown,
): Schema | undefined {
  if (!defs || typeof type !== 'string') return undefined;
  return familyMembers(defs, family).find((m) => typeOf(m) === type);
}

// The common types come first in a menu, in this order. The other types follow in the order of the
// schema.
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

// The types of a family with their titles and the first sentence of their descriptions. With `only`
// the list is limited to these types.
export function typesOf(
  defs: Defs | undefined,
  family: string,
  only?: string[] | null,
): TypeChoice[] {
  if (!defs) return [];
  // A family can have several members of one type, one for each form. The type is listed once.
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

// The title and the description of a type of a family
export function titled(
  defs: Defs | undefined,
  family: string,
  type: string,
): { label: string; description?: string } {
  return typesOf(defs, family).find((t) => t.value === type) ?? { label: type };
}

// The title of a type of a family
export function titleOf(defs: Defs | undefined, family: string, type: string): string {
  return titled(defs, family, type).label;
}

// The first sentence of a text, without its full stop. A full stop after an abbreviation such as
// 'e.g.' does not end the sentence.
export function firstSentence(text: string): string {
  const ends = /\.(?=\s+[A-Z(]|\s*$)/g;
  for (let end = ends.exec(text); end !== null; end = ends.exec(text)) {
    const sentence = text.slice(0, end.index + 1);
    if (!ABBREVIATION.test(sentence)) return sentence.slice(0, -1).trim();
  }
  return text.trim();
}

// The abbreviations whose full stops do not end a sentence, e.g. in 'Epinat et al. (2008)'
const ABBREVIATION = /\b(?:e\.g|i\.e|et al|cf|vs)\.$/i;

// The options of an object of the schema, by their keys
export function propertiesOf(node: Schema | undefined): Record<string, Schema> {
  return (node?.properties as Record<string, Schema> | undefined) ?? {};
}

// The keys of the options that an object of the schema requires
export function requiredOf(node: Schema | undefined): string[] {
  return (node?.required as string[] | undefined) ?? [];
}

// Whether a member has an option
export function hasOption(member: Schema | undefined, key: string): boolean {
  return key in propertiesOf(member);
}

// The forms that a node of the schema allows, without null and with references followed
export function formsOfNode(node: Schema, defs: Defs): Schema[] {
  const forms = Array.isArray(node.anyOf) ? (node.anyOf as Schema[]) : [node];
  return forms.map((form) => resolveRef(form, defs)).filter((form) => form.type !== 'null');
}

// The title of an option: the title in the library, or else its key
export function optionTitle(node: Schema | undefined, key: string): string {
  return typeof node?.title === 'string' ? node.title : key.replaceAll('_', ' ');
}

// The tooltip of an option: its description and its key
export function optionAbout(node: { description?: unknown } | undefined, key: string): string {
  return typeof node?.description === 'string' ? `${node.description} (${key})` : key;
}

// The choices of an option with their titles; null if the option is not a choice. In the schema a
// choice is a list of constants with titles (oneOf), or an enum, whose values are used as titles.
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

// The valid range of a number, from the limits in the schema
export function rangeOfNumber(node: Schema): ValidRange {
  const bound = (key: string) => (typeof node[key] === 'number' ? node[key] : null);
  return {
    min: bound('exclusiveMinimum') ?? bound('minimum'),
    max: bound('exclusiveMaximum') ?? bound('maximum'),
    is_min_exclusive: bound('exclusiveMinimum') !== null,
    is_max_exclusive: bound('exclusiveMaximum') !== null,
  };
}

// Whether at least one of some forms allows a number
export const withinBounds = (value: number, forms: Schema[]) =>
  forms.some(
    (form) =>
      (form.type !== 'integer' || Number.isInteger(value)) &&
      isValid(value, { valid_range: rangeOfNumber(form) }),
  );

// The name of a form among the forms of its type. It is made of the titles of the options that make
// the form different. First choice are the required options that some other form does not require,
// e.g. 'FWHM' for a Moffat PSF. Second choice are the options that the other forms do not have,
// e.g. 'RMS' for a noise that can also be given as an error map. Otherwise all required options are
// used.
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

// The first item with the highest count
const firstOfMost = <T>(items: T[], count: (item: T) => number): T | undefined =>
  items.reduce<T | undefined>(
    (most, item) => (most === undefined || count(item) > count(most) ? item : most),
    undefined,
  );

// The form that some options have, e.g. a Gaussian PSF that is given by its dispersion, and all
// forms of the same type. Among the forms whose required options are all given, the one that
// requires the most is taken. If there is none, the form that knows the most of the given options
// is taken.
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

// All units that the schema suggests, for each kind of quantity, e.g. Angstrom and nm for a
// wavelength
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
