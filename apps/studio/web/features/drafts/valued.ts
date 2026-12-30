// The options of a galaxy or a lens, and the values of its parameters, edited together.
import type { Param } from '@/entities/parameter/param';
import { lackingOf, withDefaults } from '@/entities/parameter/setting';
import type { Options } from '@/shared/lib/options';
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

// A save writes a value for each parameter, because the sheet shows one for each. If the file lacks
// some values, the piece needs a save, although it has no edits.
export const withDefaultsOf = <T extends Valued>(params: Param[]): Completion<T> => ({
  complete: (value) => ({ ...value, properties: withDefaults(value.properties, params) }),
  lackingOf: ({ properties }) => lackingOf(properties, params),
});
