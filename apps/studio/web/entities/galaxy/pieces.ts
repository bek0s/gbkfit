// Edits of the pieces of a galaxy, its components and the parts of its mass:
// added, copied, renamed and removed.
import { startOf } from '@/entities/library/newItems';
import type { Defs } from '@/entities/library/schema';
import { ownedBy } from '@/entities/parameter/owners';
import type { Param } from '@/entities/parameter/param';
import { freeName } from '@/shared/lib/freeName';
import { asList, setAt, type Options } from '@/shared/lib/options';
import { componentName, componentsOf } from './components';
import type { EditedGalaxy, GalaxyChange } from './edited';
import { inPlace, insertedAt, removedFrom } from './moves';
import { nameBase, referencesOf, withReferencesRenamed } from './parts';

type PieceList = 'components' | 'mass';

const nameOf = ({ name }: Options): string | null =>
  typeof name === 'string' && name !== '' ? name : null;

// The names of the pieces of a galaxy that have one, by what refers to them (see
// referencesOf)
export function namesOfPieces(options: Options): Record<PieceList, string[]> {
  const names = (list: PieceList) => asList(options[list]).flatMap((piece) => nameOf(piece) ?? []);
  return { components: names('components'), mass: names('mass') };
}

// The name that a component without one is given as another joins it, after
// its type: a galaxy of several has them all named, and their parameters
// with them
const nameFor = (components: Options[], index: number): string =>
  freeName(
    components[index].type ? nameBase(String(components[index].type)) : `component${index + 1}`,
    components.map((c) => c.name),
  );

// A component of a type added after the others, under a name; and those named
// with it, by the names they were shown by before
export function withComponent(
  options: Options,
  defs: Defs | undefined,
  type: string,
): { change: GalaxyChange; name: string; named: { from: string; to: string }[] } {
  const before = componentsOf(options);
  const components = before.map((c, i) => (nameOf(c) ? c : { ...c, name: nameFor(before, i) }));
  const name = freeName(
    nameBase(type),
    components.map((c) => c.name),
  );
  const added = { ...startOf(defs, 'component', type), name };
  return {
    change: { options: { ...options, components: [...components, added] }, moved: inPlace },
    name,
    named: components.flatMap((c, i) =>
      c === before[i] ? [] : [{ from: componentName(before[i], i), to: String(c.name) }],
    ),
  };
}

// A component copied after itself, with the values of its parameters
// (params: those of the galaxy), under a name; and its own, which it may be
// given with it
export function withComponentCopied(
  { options, properties }: Pick<EditedGalaxy, 'options' | 'properties'>,
  index: number,
  params: Param[],
): { change: GalaxyChange; name: string; own: string } {
  const components = componentsOf(options);
  const component = components[index];
  const own = nameOf(component) ?? nameFor(components, index);
  const name = freeName(`${own}_copy`, [...components.map((c) => c.name), own]);
  // (the parameters of one without a name have no prefix)
  const prefix = nameOf(component) ? `${own}_` : '';
  const copied = ownedBy(params, ['components', index])
    .filter((p) => p.name.startsWith(prefix) && p.name in properties)
    .map((p) => [`${name}_${p.name.slice(prefix.length)}`, properties[p.name]]);
  return {
    change: {
      options: {
        ...options,
        components: components.flatMap((c, i) =>
          i === index
            ? [
                { ...c, name: own },
                { ...structuredClone(c), name },
              ]
            : [c],
        ),
      },
      properties: { ...properties, ...Object.fromEntries(copied) },
      moved: insertedAt(['components'], index + 1),
    },
    name,
    own,
  };
}

// The components that a part of the mass can follow (e.g. a traced disk, a
// disk; a traced spheroid, a spheroid): those of its kind, the last word of
// their types
export function followable(components: Options[], type: unknown): Options[] {
  return components.filter((c) => nameBase(String(c.type)) === nameBase(String(type)));
}

// A part of the mass of a type added after the others, under a name: one that
// follows a component is given the first that it can follow (else the first),
// and its name
export function withMass(
  options: Options,
  defs: Defs | undefined,
  type: string,
): { change: GalaxyChange; name: string } {
  const [components, mass] = [componentsOf(options), asList(options.mass)];
  const follow = followable(components, type)[0] ?? components[0];
  const followed = follow && componentName(follow, components.indexOf(follow));
  const references = Object.entries(referencesOf(defs, 'mass_component', type))
    .filter(([, what]) => what === 'components')
    .map(([key]) => [key, followed]);
  const extra: Options = Object.fromEntries(references);
  const names = mass.map((m) => m.name);
  const name = freeName(
    typeof extra.component === 'string' && !names.includes(extra.component)
      ? extra.component
      : nameBase(type),
    names,
  );
  const added = startOf(defs, 'mass_component', type, [], { ...extra, name });
  return {
    change: {
      options: {
        ...options,
        // (mass needs the distance of its galaxy, to turn arcsec into kpc)
        distance: options.distance === undefined ? { type: 'parameter' } : options.distance,
        mass: [...mass, added],
      },
    },
    name,
  };
}

// A piece renamed, with what refers to it by name (e.g. the mass that follows
// a component)
export function withPieceNamed(
  options: Options,
  defs: Defs | undefined,
  list: PieceList,
  index: number,
  name: string,
): GalaxyChange {
  const before = asList(options[list])[index]?.name;
  const named = setAt(options, [list, index, 'name'], name);
  return {
    options:
      typeof before === 'string' ? withReferencesRenamed(defs, named, list, before, name) : named,
    moved: inPlace,
  };
}

export function withoutPiece(options: Options, list: PieceList, index: number): GalaxyChange {
  return { options: setAt(options, [list, index], undefined), moved: removedFrom([list], index) };
}
