// The parameters of a galaxy and their properties, kept in step with its options as they
// are edited: the names and the sizes of parameters follow the names of its components, the
// place of a trait in its list, the number of its rings.
import { getAt, type Options, type Path } from '@/entities/library/schema';
import { ownerKey } from './owners';
import { keyName, type Param, type Properties } from './param';
import { resized } from './resample';
import { withTiesRenamed } from './ties';

// Where an edit moved the options to, by their paths, null for one gone: the second velocity
// trait is the first now, as the first was removed
export type OwnerMap = (owner: Path) => Path | null;

// The radii of the rings of a component
type Radii = (component: number) => number[];

// The properties in step with a change of the parameters, from those of one valid
// description to the next: those of parameters that moved are renamed, also in the
// expressions that name them, those of parameters gone are removed, and those of another
// size are resampled, by the radii of the rings of their component where these are known
// before and after. Keys of no parameter before are kept as they are.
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
      // One that a moved parameter took the name of gives way to it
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

// What the parameters before an edit are after it, by their names before. Of the option
// that its own moved to, a parameter is the one of the same name; else, where the option has
// as many as before and all are named anew, the one in its place. Where its option did not
// move, it is the one of its name whatever makes that now, as the only trait of a component
// that is one of a list since.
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

// The radii of the elements of a parameter of a component, if they are of its rings
function ringsOf({ owner, size }: Param, radii: Radii): number[] | undefined {
  const [section, component] = owner;
  if (section !== 'components' || typeof component !== 'number') return undefined;
  const rings = radii(component);
  return rings.length === size ? rings : undefined;
}

// The parameters of a galaxy of which the library makes only some parts, for an error in the
// others: those of the parts made, and those of the others as they were before, of the
// options they moved to since, if these are still there; in the order they were. A part is a
// component, a part of the mass, or an option of the galaxy.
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
