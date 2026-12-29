// The options of a galaxy or a lens, and the properties of its parameters,
// edited as one.
import type { Options } from '@/entities/library/schema';
import type { Param } from '@/entities/parameter/param';
import { lackingOf, withDefaults } from '@/entities/parameter/setting';
import type { DraftForm } from './useDraft';
import type { Completion } from './useSaving';

export interface Valued {
  options: Options;
  properties: Options;
}

export const VALUED: DraftForm<Valued> = {
  read: ({ content, values }) => ({ options: content, properties: values ?? {} }),
  write: ({ options, properties }) => ({ content: options, values: properties }),
};

// A value for each parameter is saved, as its box shows it: one whose file
// lacks some is not as saved, though not edited
export const withDefaultsOf = <T extends Valued>(params: Param[]): Completion<T> => ({
  complete: (value) => ({ ...value, properties: withDefaults(value.properties, params) }),
  lackingOf: ({ properties }) => lackingOf(properties, params),
});
