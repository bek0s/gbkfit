// A galaxy that is being edited: its options and the properties of its parameters.
//
// The names and the sizes of the parameters follow from the options, but only the library can tell
// them. So after an edit of the options there are two steps. First the properties stay as they are,
// and the edit is remembered in `moves`. When the library has described the new options, the
// properties are carried over: renamed where an edit has moved their owner, resampled to a new
// number of rings, or removed if their parameter is gone.
//
// The galaxy itself knows which options its properties belong to, so this also works for the states
// that undo and redo return to.
import type { Param, Properties } from '@/entities/parameter/param';
import { transition, type OwnerMap } from '@/entities/parameter/transition';
import type { Options } from '@/shared/lib/options';
import { withOpacitiesInStep } from './components';
import { inTurn } from './moves';

// The options of a galaxy, and their parameters as the library describes them
export interface GalaxyDescription {
  options: Options;
  params: Param[];
}

export interface EditedGalaxy {
  options: Options;
  properties: Properties;
  // `described` is the description that the properties belong to, null before the first one.
  // `moves` are the edits since then, in their order.
  described: GalaxyDescription | null;
  moves: OwnerMap[];
}

// An edit of a galaxy: new options or new properties. `moved` says how the edit moves the owners of
// the parameters. It is not given if the edit moves none.
export interface GalaxyChange {
  options?: Options;
  properties?: Properties;
  moved?: OwnerMap;
}

export function withChange(
  galaxy: EditedGalaxy,
  { options = galaxy.options, properties = galaxy.properties, moved }: GalaxyChange,
): EditedGalaxy {
  return {
    ...galaxy,
    options: withOpacitiesInStep(options),
    properties,
    moves: moved ? [...galaxy.moves, moved] : galaxy.moves,
  };
}

// Whether the properties belong to the current options
export const isInStep = ({ options, described }: EditedGalaxy): boolean =>
  described?.options === options;

// The galaxy after the library has described its options. If the description belongs to other
// options, the galaxy stays as it is.
export function withDescription(
  galaxy: EditedGalaxy,
  description: GalaxyDescription,
): EditedGalaxy {
  const { options, properties, described, moves } = galaxy;
  if (description.options !== options || isInStep(galaxy)) return galaxy;
  return {
    options,
    properties:
      described === null
        ? properties
        : transition(properties, described.params, description.params, inTurn(moves)),
    described: description,
    moves: [],
  };
}
