// The colours of the parts of a galaxy, wherever they are drawn: on its
// screen, and the curves of a fit of it.
import { partColour } from '@/shared/design/palette';
import { asList, type Options } from '@/shared/lib/options';
import { componentName, componentsOf } from './components';

// A component of a galaxy, or a part of its mass: its name and its colour
// (a token)
export interface ColouredPart {
  name: string;
  colour: string;
}

// The component a part of the mass follows, if any (e.g. of a traced disk;
// of a disk of the mass, by its surface or its heights)
function followedOf(item: Options): string | null {
  for (const where of [item, item.surface, item.vertical]) {
    if (
      typeof where === 'object' &&
      where !== null &&
      typeof (where as Options).component === 'string'
    )
      return (where as Options).component as string;
  }
  return null;
}

// The components of a galaxy and the parts of its mass, in their order,
// each with its colour: a component, that of its place; a part of the
// mass, that of the component it follows, else the colours after those of
// the components, in turn
export function partsOf(galaxy: Options): { components: ColouredPart[]; mass: ColouredPart[] } {
  const components = componentsOf(galaxy).map((component, i) => ({
    name: componentName(component, i),
    colour: partColour(i),
  }));
  let next = components.length;
  const mass = asList(galaxy.mass).map((item) => ({
    name: String(item.name ?? ''),
    colour: components.find(({ name }) => name === followedOf(item))?.colour ?? partColour(next++),
  }));
  return { components, mass };
}

// The colours of parts, by their names
export function coloursOf(parts: ColouredPart[]): Map<string, string> {
  return new Map(parts.map(({ name, colour }) => [name, colour]));
}
