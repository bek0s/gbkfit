// What the rows of the options of a sheet share, given once by the sheet.
import { createContext, useContext } from 'react';
import type { Defs } from '@/entities/library/schema';

export interface OptionsScope {
  // The library's schema
  defs: Defs;
  // The blocks of the project that options can name, by their folder
  blocks: Record<string, string[]>;
  // The names of the parts of the piece that its options can name, by what they
  // name, e.g. the components of a galaxy, which a disk follows
  parts?: Record<string, string[]>;
  // What a number that is not given reads as, e.g. 'auto' of the options of a
  // galaxy, which the library then works out
  emptyNumber?: string;
  // The options of the piece that the data of a fit give while they are not
  fromData?: string[];
  // The units that a quantity starts in, before the first that it takes, e.g.
  // that of the channels of an observation
  units?: string[];
  // Whether its numbers have sliders too, where they can (see sliderOf)
  hasSliders?: boolean;
}

export const OptionsContext = createContext<OptionsScope | null>(null);

export function useOptionsScope(): OptionsScope {
  const scope = useContext(OptionsContext);
  if (scope === null) throw new Error('a row of an option is used out of a sheet of options');
  return scope;
}
