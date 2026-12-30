// The types of the components of a galaxy, as the library describes them (see the server's
// /library). A type has parts, e.g. its rings, its density and its velocity, in an order that is
// easy to read. A part is a member of a family, a list of members, or a set of options without a
// type, e.g. the rings. The options of a type that are not parts are its settings.
import { startOfMember } from '@/entities/library/newItems';
import {
  memberOf,
  propertiesOf,
  requiredOf,
  type Defs,
  type Schema,
} from '@/entities/library/schema';
import type { ComponentType } from '@/shared/api/contract';
import { isObject, type Options } from '@/shared/lib/options';
import { lineList, lineName } from './components';

export type ComponentTypes = Record<string, ComponentType>;

// A part of a type of component, or the height traits that go with a part
export interface PartInfo {
  // The key of the option, its title and its description
  option: string;
  title: string;
  description?: string;
  // The family of the items, e.g. 'vpt', or else the definition of the part's own options, e.g.
  // 'Nodes' or 'Clouds'
  family: string | null;
  def: string | null;
  // `many` says whether the part is a list of items, and `optional` whether it can be left out.
  // `nullable` says whether an item of the list can be null, e.g. a velocity that does not change
  // with height.
  many: boolean;
  optional: boolean;
  nullable: boolean;
  // The types of the family that this component accepts, null for all; and the directions that its
  // traits can have, null if they have no direction
  types: string[] | null;
  directions: string[] | null;
  // The height traits that go with the traits of this part
  heights: PartInfo | null;
}

// The options that are set in the head of a component and not in a row
export const HEAD_OPTIONS = new Set(['type', 'name']);

// The part for one option of a type of component; null if the type does not have the option
function partOf(
  defs: Defs,
  member: Schema,
  option: string,
  kind: ComponentType | undefined,
  heights: string | null,
): PartInfo | null {
  const property = propertiesOf(member)[option];
  const required = requiredOf(member);
  if (!property) return null;
  const branches = ((property.anyOf as Schema[] | undefined) ?? [property]).filter(
    (b) => b.type !== 'null',
  );
  const list = branches.find((b) => b.type === 'array');
  const items = list?.items as Schema | undefined;
  const itemBranches = (items?.anyOf as Schema[] | undefined) ?? (items ? [items] : []);
  const ref = [...branches, ...itemBranches]
    .map((b) => b.$ref)
    .find((r): r is string => typeof r === 'string');
  const name = ref?.replace('#/$defs/', '') ?? null;
  // The definition of a family is a choice of members with types
  const isFamily = name !== null && isFamilyDef(defs, name);
  const family = isFamily ? name : null;
  const directions =
    family === 'vpt'
      ? (kind?.directions ?? null)
      : family === 'dpt'
        ? (kind?.dispersion_directions ?? null)
        : null;
  return {
    option,
    title: typeof property.title === 'string' ? property.title : option,
    description: typeof property.description === 'string' ? property.description : undefined,
    family,
    def: isFamily ? null : name,
    // Rings can also be given as a list of radii, but these are not items of a family
    many: list !== undefined && family !== null,
    optional: !required.includes(option),
    nullable: itemBranches.some((b) => b.type === 'null'),
    types: family ? (kind?.traits[family] ?? null) : null,
    directions,
    heights: heights ? partOf(defs, member, heights, kind, null) : null,
  };
}

// Whether a definition is a family, i.e. whether its members have types
function isFamilyDef(defs: Defs, name: string): boolean {
  const node = defs[name];
  const members = (node?.oneOf as Schema[] | undefined) ?? [];
  return members.some((m) => {
    const forms = (m.oneOf as Schema[] | undefined) ?? [m];
    return forms.some(
      (f) => (f.properties as Record<string, Schema> | undefined)?.type?.const !== undefined,
    );
  });
}

// The parts of a type of component, in their order
export function partsOfType(
  defs: Defs | undefined,
  types: ComponentTypes | undefined,
  type: unknown,
): PartInfo[] {
  if (!defs || !types || typeof type !== 'string') return [];
  const member = memberOf(defs, 'component', type);
  const kind = types[type];
  if (!member || !kind) return [];
  return kind.parts
    .map((p) => partOf(defs, member, p.option, kind, p.heights))
    .filter((p): p is PartInfo => p !== null);
}

// The parts of a type of mass, e.g. the profile of a halo: the options that are members of families
export function partsOfMass(defs: Defs | undefined, type: unknown): PartInfo[] {
  const member = memberOf(defs, 'mass_component', type);
  if (!defs || !member) return [];
  return Object.keys(propertiesOf(member))
    .map((option) => partOf(defs, member, option, undefined, null))
    .filter((part): part is PartInfo => part !== null && part.family !== null);
}

// The options that a part without a type starts with, e.g. the clouds of a disk. They are the
// library's example.
export function startOfPart(defs: Defs | undefined, { def }: PartInfo): Options {
  return def === null ? {} : startOfMember(defs?.[def]);
}

// A trait with a direction that its part accepts. If its own direction is not accepted, the trait
// gets the first one that is.
export function withDirection(trait: Options, { directions }: PartInfo): Options {
  const isTaken = typeof trait.direction !== 'string' || !directions?.length;
  return isTaken || directions.includes(trait.direction as string)
    ? trait
    : { ...trait, direction: directions[0] };
}

// The settings of a type of component: the options that are not parts, not heights of parts, and
// not set in the head
export function settingsOfType(
  defs: Defs | undefined,
  types: ComponentTypes | undefined,
  type: unknown,
): string[] {
  if (!defs || !types || typeof type !== 'string') return [];
  const member = memberOf(defs, 'component', type);
  if (!member) return [];
  const parts = new Set(
    (types[type]?.parts ?? []).flatMap((p) => [p.option, ...(p.heights ? [p.heights] : [])]),
  );
  return Object.keys(propertiesOf(member)).filter(
    (key) => !parts.has(key) && !HEAD_OPTIONS.has(key),
  );
}

// What the options of an item refer to by name. For example, the option `component` of a part of
// the mass refers to 'components' (see the library's config_references).
export function referencesOf(
  defs: Defs | undefined,
  family: string,
  type: unknown,
): Record<string, string> {
  if (!defs) return {};
  const properties = propertiesOf(memberOf(defs, family, type));
  return Object.fromEntries(
    Object.entries(properties)
      .filter(([, p]) => typeof p.references === 'string')
      .map(([key, p]) => [key, p.references as string]),
  );
}

// The base for the name of a new component, which is the last word of its type, e.g. 'disk' for a
// thin disk
export function nameBase(type: string): string {
  return type.split('_').pop() ?? type;
}

// The light of a component in a few words, e.g. 'lines halpha nii6583', 'continuum sdss_r' or
// 'dust'. It is the title of its role with its lines or bands.
export function roleText(types: ComponentTypes | undefined, component: Options): string {
  const role =
    typeof component.type === 'string'
      ? types?.[component.type]?.role_title.toLowerCase()
      : undefined;
  const names = lineList(component.lines ?? component.bands).map(lineName);
  return [role ?? String(component.type ?? ''), ...names].join(' ');
}

// The family of an option of a type, e.g. 'halo_profile' for the profile of a halo; null if the
// values of the option are not members of a family
export function familyOfOption(
  defs: Defs | undefined,
  family: string,
  type: unknown,
  option: string,
): string | null {
  const property = (
    memberOf(defs, family, type)?.properties as Record<string, Schema> | undefined
  )?.[option];
  if (!property) return null;
  const branches = (property.anyOf as Schema[] | undefined) ?? [property];
  const ref = branches.map((b) => b.$ref).find((r): r is string => typeof r === 'string');
  return ref ? ref.replace('#/$defs/', '') : null;
}

// The options of a galaxy after a component or a part of its mass was renamed. All options that
// refer to it by name are changed, at any depth (see referencesOf). A traced disk, for example,
// names a component, and a gravity can name the parts of the mass that it screens.
export function withReferencesRenamed(
  defs: Defs | undefined,
  options: Options,
  what: 'components' | 'mass',
  from: string,
  to: string,
): Options {
  const renamed = (value: unknown) => (value === from ? to : value);
  const walk = (family: string, value: unknown): unknown => {
    if (Array.isArray(value)) return value.map((item) => walk(family, item));
    if (!isObject(value) || typeof value.type !== 'string') return value;
    const refs = referencesOf(defs, family, value.type);
    return Object.fromEntries(
      Object.entries(value).map(([key, item]) => {
        if (refs[key] === what)
          return [key, Array.isArray(item) ? item.map(renamed) : renamed(item)];
        const inner = familyOfOption(defs, family, value.type, key);
        return [key, inner ? walk(inner, item) : item];
      }),
    );
  };
  const next = { ...options };
  for (const [key, family] of [
    ['components', 'component'],
    ['mass', 'mass_component'],
    ['gravity', 'gravity'],
  ] as const) {
    if (next[key] !== undefined) next[key] = walk(family, next[key]);
  }
  return next;
}
