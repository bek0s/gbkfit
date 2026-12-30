// Keeps the properties of the parameters of a galaxy matched to its options while the user edits
// them. The names and the sizes of the parameters depend on the names of the components, on the
// places of the traits in their lists, and on the number of rings.
import { getAt, type Options, type Path } from '@/shared/lib/options';
import { ownerKey } from './owners';
import { keyName, type Param, type Properties } from './param';
import { resized } from './resample';
import { withTiesRenamed } from './ties';

// Where an edit has moved an option, by its path; null for an option that is gone. For example,
// when the first velocity trait is removed, the second one becomes the first.
export type OwnerMap = (owner: Path) => Path | null;

// The radii of the rings of a component
type Radii = (component: number) => number[];

// The properties after the parameters have changed. `before` and `after` are the parameters in the
// previous and in the new description. A parameter that has moved is renamed, also in expressions.
// The properties of a parameter that is gone are removed. A property of another size is resampled,
// by the radii of the rings if they are known before and after. A key that belonged to no parameter
// is kept.
export function transition(
  properties: Properties,
  before: Param[],
  after: Param[],
  moved: OwnerMap | null,
  radii: { before: Radii; after: Radii },
): Properties {
  const known = byName(before);
  const now = moved ? movedParams(before, after, moved) : byName(after);
  const renamed = (name: string) => now.get(name)?.name ?? name;
  const result: Properties = {};
  for (const [key, given] of Object.entries(properties)) {
    const property = withTiesRenamed(given, renamed);
    const name = keyName(key);
    const old = known.get(name);
    const param = now.get(name);
    if (old === undefined) {
      // A parameter that has moved may have taken this name, and then comes first
      if (!(key in result)) result[key] = property;
    } else if (param !== undefined) {
      result[param.name + key.slice(name.length)] =
        param.size === old.size
          ? property
          : resized(property, param.size, ringsOf(old, radii.before), ringsOf(param, radii.after));
    }
  }
  return result;
}

const byName = (params: Param[]) => new Map(params.map((p) => [p.name, p]));

// The new parameter for each old one, by the old name. If the owner of a parameter has moved, the
// parameter of the same name in the new owner is taken. If all parameters of the owner have new
// names and their number is the same, they are matched by their places. If the owner has not moved,
// the parameter of the same name is taken, whatever owns it now. That happens when the only trait
// of a component becomes the first of a list.
function movedParams(before: Param[], after: Param[], moved: OwnerMap): Map<string, Param> {
  const moves = before.map((param) => {
    const owner = moved(param.owner);
    return { param, owner: owner && ownerKey(owner) };
  });
  const known = byName(after);
  const now = new Map<string, Param>();
  for (const { param, owner } of moves) {
    if (owner === null) continue;
    const olds = moves.filter((move) => move.owner === owner).map((move) => move.param);
    const news = after.filter((p) => ownerKey(p.owner) === owner);
    const named = (name: string) => news.find((p) => p.name === name);
    const areRenamed = olds.length === news.length && !olds.some((p) => named(p.name));
    const isInPlace = owner === ownerKey(param.owner);
    const next =
      named(param.name) ??
      (areRenamed ? news[olds.indexOf(param)] : undefined) ??
      (isInPlace ? known.get(param.name) : undefined);
    if (next) now.set(param.name, next);
  }
  return now;
}

// The radii that belong to the elements of a parameter; undefined if the elements are not rings
function ringsOf({ owner, size }: Param, radii: Radii): number[] | undefined {
  const [section, component] = owner;
  if (section !== 'components' || typeof component !== 'number') return undefined;
  const rings = radii(component);
  return rings.length === size ? rings : undefined;
}

// The parameters of a galaxy when the library can only describe some of its parts, because the
// others have an error. The described parts have their new parameters. The other parts keep their
// previous ones, if the part is still there after the edits. A part is here a component, a part of
// the mass, or an option of the galaxy. The order stays.
export function withPartsBefore(
  before: Param[],
  made: Param[],
  moved: OwnerMap | null,
  options: Options,
): Param[] {
  const partOf = (owner: Path) => owner.slice(0, typeof owner[1] === 'number' ? 2 : 1);
  const keyOf = (p: Param) => ownerKey(partOf(p.owner));
  const areMade = new Set(made.map(keyOf));
  const kept = before.flatMap((p): Param[] => {
    const owner = moved ? moved(p.owner) : p.owner;
    if (owner === null) return [];
    const isThere = getAt(options, partOf(owner)) !== undefined;
    return isThere || areMade.has(ownerKey(partOf(owner))) ? [{ ...p, owner }] : [];
  });
  const keys = [...new Set([...kept, ...made].map(keyOf))];
  return keys.flatMap((key) => (areMade.has(key) ? made : kept).filter((p) => keyOf(p) === key));
}
