// Ties of parameters, i.e. properties that are expressions of other parameters.
import type { Path } from '@/shared/lib/options';
import { ownerKey } from './owners';
import { keyName, type Param, type Properties } from './param';
import { settingOf } from './setting';

// A name in an expression, e.g. of a parameter
const NAME = /[A-Za-z_]\w*/g;

// An expression in which the names are replaced
export function withNames(expression: string, replaced: (name: string) => string): string {
  return expression.replace(NAME, replaced);
}

// A property in which the names in its expression, or in the expressions of its elements, are
// replaced
export function withTiesRenamed(property: unknown, replaced: (name: string) => string): unknown {
  if (typeof property === 'string') return withNames(property, replaced);
  return Array.isArray(property)
    ? property.map((item) => withTiesRenamed(item, replaced))
    : property;
}

// The owner of a parameter without the option inside it: a component, a part of the mass, or
// another item of the options, e.g. an observation of a fit
function makerOf(owner: Path): string {
  const at = owner.findIndex((key) => key === 'components' || key === 'mass');
  return ownerKey(owner.slice(0, Math.max(at, 0) + 2));
}

// The kind of a parameter, whatever owns it, e.g. a position angle in degrees
function kindOf(param: Pick<Param, 'name' | 'title' | 'unit'>): string {
  return `${param.title ?? param.name.slice(param.name.lastIndexOf('_') + 1)}, ${param.unit}`;
}

// The names of all parameters that follow a parameter, directly or through others. The parameter
// itself is one of them.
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

// The parameters that a parameter can be tied to. They are of the same kind but belong to another
// component, and have the same size or a single value. A parameter that already follows this one is
// left out, because the ties would form a loop. A solved parameter is left out too, because its
// value is only known after the others.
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

// The values of a parameter that is tied to another one, or to one of its elements, e.g. 'gas_vsys'
// or 'gas_posa[0]'. The other parameter can itself be tied. Any other expression has no values
// here, because only the fit computes it.
export function tiedValues(expression: string, properties: Properties, params: Param[]): number[] {
  const match = /^\s*([A-Za-z_]\w*)\s*(?:\[\s*(\d+)\s*\])?\s*$/.exec(expression);
  const other = match && params.find((p) => p.name === match[1]);
  if (!match || !other) return [];
  const setting = settingOf(properties, other);
  // The parameter is taken out of the list, so that a loop of ties ends
  const others = params.filter((p) => p !== other);
  const values =
    setting.kind === 'tied'
      ? tiedValues(setting.expression, properties, others)
      : 'values' in setting
        ? setting.values
        : [];
  if (match[2] === undefined || values.length === 0) return values;
  // A single value counts for every element
  const value = values.length === 1 ? values[0] : values[Number(match[2])];
  return value === undefined ? [] : [value];
}
