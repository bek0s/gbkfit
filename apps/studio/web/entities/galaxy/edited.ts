// A galaxy being edited: its options, and the properties of its parameters.
// The names and the sizes of the parameters follow the options, and only the
// library can tell them. So as options change, the properties stay those of
// the options described last, with what the edits since then moved, until
// the library has described the new ones: then they are carried over
// (renamed where an edit moved what owns them, e.g. a trait removed before
// others; resampled to a new number of rings; those of parameters gone,
// removed). A galaxy says itself what its properties are of, so that this
// holds wherever undo and redo lead.
import { getAt, type Options } from '@/entities/library/schema';
import type { Param, Properties } from '@/entities/parameter/param';
import { transition, type OwnerMap } from '@/entities/parameter/transition';
import { ringRadii, withOpacitiesInStep } from './components';
import { inTurn } from './moves';

// What the library says of the options of a galaxy: its parameters, and the
// length (kpc) of an arcsec at it, if its distance has none (e.g. from its
// redshift)
export interface GalaxyDescription {
  options: Options;
  params: Param[];
  kpcPerArcsec: number | null;
}

export interface EditedGalaxy {
  options: Options;
  properties: Properties;
  // What its properties are of (null: not described yet), and what the edits
  // since moved, in turn
  described: GalaxyDescription | null;
  moves: OwnerMap[];
}

// A change of a galaxy: other options or properties, and where it moves what
// owns parameters (none: it moves nothing that it can tell)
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

// Whether its properties are of its options
export const isInStep = ({ options, described }: EditedGalaxy): boolean =>
  described?.options === options;

// The galaxy once the library has described its options (as it is, if they
// are other options)
export function withDescription(
  galaxy: EditedGalaxy,
  description: GalaxyDescription,
): EditedGalaxy {
  const { options, properties, described, moves } = galaxy;
  if (description.options !== options || isInStep(galaxy)) return galaxy;
  const radiiOf = (options: Options) => (component: number) =>
    ringRadii(getAt(options, ['components', component, 'rnodes']));
  return {
    options,
    properties:
      described === null
        ? properties
        : transition(properties, described.params, description.params, inTurn(moves), {
            before: radiiOf(described.options),
            after: radiiOf(options),
          }),
    described: description,
    moves: [],
  };
}
