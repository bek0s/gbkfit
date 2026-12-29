// The options of a galaxy or a lens, and the properties of its parameters: two
// files of the project (its block, and the params block of its name), edited
// as one.
import { isObject, type Options } from '@/entities/library/schema';
import { lackingOf, withDefaults, type Param } from '@/entities/parameter/params';
import { isSame } from '@/shared/lib/same';
import type { DraftForm } from './useDraft';
import type { Completion } from './useSaving';

export interface Valued {
  options: Options;
  properties: Options;
}

const propertiesOf = (params: Options | undefined): Options =>
  isObject(params?.properties) ? params.properties : {};

export const VALUED: DraftForm<Valued> = {
  hasValues: true,
  read: (options, params) => ({ options, properties: propertiesOf(params) }),
  // (the other options of the params block, e.g. its priors, as they were)
  write: ({ options, properties }, params) => [
    options,
    isSame(properties, propertiesOf(params)) ? params : { ...params, properties },
  ],
};

// A value for each parameter is saved, as its box shows it: one whose file
// lacks some is not as saved, though not edited
export const withDefaultsOf = (params: Param[]): Completion<Valued> => ({
  complete: ({ options, properties }) => ({
    options,
    properties: withDefaults(properties, params),
  }),
  lackingOf: ({ properties }) => lackingOf(properties, params),
});
