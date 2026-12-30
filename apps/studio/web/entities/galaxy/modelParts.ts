// Edits that add, copy, rename and remove the components of a galaxy and the parts of its mass.
import { startOf } from '@/entities/library/newItems';
import type { Defs } from '@/entities/library/schema';
import { ownedBy } from '@/entities/parameter/owners';
import type { Param } from '@/entities/parameter/param';
import { freeName } from '@/shared/lib/freeName';
import { asList, setAt, type Options } from '@/shared/lib/options';
import { componentName, componentsOf } from './components';
import type { EditedGalaxy, GalaxyChange } from './edited';
import { unmoved, insertedAt, removedFrom } from './moves';
import { nameBase, referencesOf, withReferencesRenamed } from './parts';

type PartList = 'components' | 'mass';

const nameOf = ({ name }: Options): string | null =>
  typeof name === 'string' && name !== '' ? name : null;

// The names of the components and of the parts of the mass, for the options that refer to them (see
// referencesOf)
export function namesOfParts(options: Options): Record<PartList, string[]> {
  const names = (list: PartList) => asList(options[list]).flatMap((piece) => nameOf(piece) ?? []);
  return { components: names('components'), mass: names('mass') };
}

// The name for a component that has none, made from its type. If a galaxy has several components,
// all of them need a name, which is then part of the names of their parameters.
const nameFor = (components: Options[], index: number): string =>
  freeName(
    components[index].type ? nameBase(String(components[index].type)) : `component${index + 1}`,
    components.map((c) => c.name),
  );

// Add a component of a type at the end, with a name. `named` lists the components that also got a
// name now. `from` is the name under which such a component was shown before.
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
    change: { options: { ...options, components: [...components, added] }, moved: unmoved },
    name,
    named: components.flatMap((c, i) =>
      c === before[i] ? [] : [{ from: componentName(before[i], i), to: String(c.name) }],
    ),
  };
}

// Copy a component, with the values of its parameters, and put the copy after it. `name` is the
// name of the copy. `own` is the name of the original, which may have got it only now.
export function withComponentCopied(
  { options, properties }: Pick<EditedGalaxy, 'options' | 'properties'>,
  index: number,
  params: Param[],
): { change: GalaxyChange; name: string; own: string } {
  const components = componentsOf(options);
  const component = components[index];
  const own = nameOf(component) ?? nameFor(components, index);
  const name = freeName(`${own}_copy`, [...components.map((c) => c.name), own]);
  // The parameters of a component without a name have no prefix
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

// The components that a type of mass can follow. A traced disk can follow a disk, and a traced
// spheroid a spheroid. The last word of the two types must be the same.
export function followable(components: Options[], type: unknown): Options[] {
  return components.filter((c) => nameBase(String(c.type)) === nameBase(String(type)));
}

// Add a part of a type to the mass, at the end, with a name. A type that follows a component gets
// the first component that it can follow, or else the first of all.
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
        // A mass needs the distance of the galaxy to turn arcsec into kpc
        distance: options.distance === undefined ? { type: 'parameter' } : options.distance,
        mass: [...mass, added],
      },
    },
    name,
  };
}

// Rename a component or a part of the mass, also in the options that refer to it by name
export function withPartNamed(
  options: Options,
  defs: Defs | undefined,
  list: PartList,
  index: number,
  name: string,
): GalaxyChange {
  const before = asList(options[list])[index]?.name;
  const named = setAt(options, [list, index, 'name'], name);
  return {
    options:
      typeof before === 'string' ? withReferencesRenamed(defs, named, list, before, name) : named,
    moved: unmoved,
  };
}

export function withoutPart(options: Options, list: PartList, index: number): GalaxyChange {
  return { options: setAt(options, [list, index], undefined), moved: removedFrom([list], index) };
}
