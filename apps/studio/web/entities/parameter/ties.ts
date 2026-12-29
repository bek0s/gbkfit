// The ties of parameters: a property that is an expression of others.
import type { Path } from '@/entities/library/schema';
import { ownerKey } from './owners';
import { keyName, type Param, type Properties } from './param';
import { settingOf } from './setting';

// A name in an expression, as of a parameter
const NAME = /[A-Za-z_]\w*/g;

// An expression with its names replaced
export function withNames(expression: string, replaced: (name: string) => string): string {
  return expression.replace(NAME, replaced);
}

// A property with the names in its expression replaced, or in those of its elements
export function withTiesRenamed(property: unknown, replaced: (name: string) => string): unknown {
  if (typeof property === 'string') return withNames(property, replaced);
  return Array.isArray(property)
    ? property.map((item) => withTiesRenamed(item, replaced))
    : property;
}

// What makes a parameter: the component or the part of the mass of a galaxy, or another
// item of its options, as an observation of a fit
function makerOf(owner: Path): string {
  const at = owner.findIndex((key) => key === 'components' || key === 'mass');
  return ownerKey(owner.slice(0, Math.max(at, 0) + 2));
}

// What a parameter is, whatever makes it, as a position angle
function kindOf(param: Pick<Param, 'name' | 'title' | 'unit'>): string {
  return `${param.title ?? param.name.slice(param.name.lastIndexOf('_') + 1)}, ${param.unit}`;
}

// The names of the parameters that follow one, itself among them: those tied to it,
// directly or through others
function followersOf(name: string, properties: Properties): Set<string> {
  const ties = Object.entries(properties).flatMap(([key, property]) =>
    [property]
      .flat()
      .flatMap((item) =>
        typeof item === 'string' ? [{ name: keyName(key), reads: item.match(NAME) ?? [] }] : [],
      ),
  );
  const followers = new Set([name]);
  for (let before = 0; before < followers.size;) {
    before = followers.size;
    for (const tie of ties)
      if (tie.reads.some((read) => followers.has(read))) followers.add(tie.name);
  }
  return followers;
}

// The parameters that a parameter is offered to be tied to: the same one of the other
// components, as their position angles, of its size or of one value. Those that follow it
// are left out, as a tie to one would go round in a circle, and those solved, which are
// known only after it.
export function tieChoices<
  P extends Pick<Param, 'name' | 'title' | 'size' | 'unit' | 'default' | 'owner'>,
>(param: P, params: P[], properties: Properties): P[] {
  const followers = followersOf(param.name, properties);
  const [kind, maker] = [kindOf(param), makerOf(param.owner)];
  return params.filter(
    (p) =>
      kindOf(p) === kind &&
      makerOf(p.owner) !== maker &&
      (p.size === 1 || p.size === param.size) &&
      !followers.has(p.name) &&
      settingOf(properties, p).kind !== 'solved',
  );
}

// The values of a parameter tied to another, or to an element of it, as 'gas_vsys' or
// 'gas_posa[0]': those of the other, which can be tied to a third. An expression has none:
// its values are the fit's to say.
export function tiedValues(expression: string, properties: Properties, params: Param[]): number[] {
  const match = /^\s*([A-Za-z_]\w*)\s*(?:\[\s*(\d+)\s*\])?\s*$/.exec(expression);
  const other = match && params.find((p) => p.name === match[1]);
  if (!match || !other) return [];
  const setting = settingOf(properties, other);
  // Without the other, ties that go round in a circle end
  const others = params.filter((p) => p !== other);
  const values =
    setting.kind === 'tied'
      ? tiedValues(setting.expression, properties, others)
      : 'values' in setting
        ? setting.values
        : [];
  if (match[2] === undefined || values.length === 0) return values;
  // One value is that of every element
  const value = values.length === 1 ? values[0] : values[Number(match[2])];
  return value === undefined ? [] : [value];
}
