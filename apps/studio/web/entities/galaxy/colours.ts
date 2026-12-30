// The colours of the components of a galaxy and of the parts of its mass. They are the same on the
// screen of the galaxy and in the curves of a fit.
import { partColour } from '@/shared/design/palette';
import { asList, type Options } from '@/shared/lib/options';
import { componentName, componentsOf } from './components';

// The name and the colour (a token) of a component or of a part of the mass
export interface ColouredPart {
  name: string;
  colour: string;
}

// The component that a part of the mass follows; null if it follows none. A traced disk names the
// component itself. A disk of mass can follow a component with its surface or with its heights.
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

// The components of a galaxy and the parts of its mass, in their order, with their colours. A
// component gets the colour of its place. A part of the mass gets the colour of the component that
// it follows. The other parts of the mass get the next free colours.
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

// The colours by the names of the components or of the parts of the mass
export function coloursOf(parts: ColouredPart[]): Map<string, string> {
  return new Map(parts.map(({ name, colour }) => [name, colour]));
}
