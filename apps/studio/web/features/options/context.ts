// What all rows of options in a sheet share. The sheet provides it.
import { createContext, useContext } from 'react';
import type { Defs } from '@/entities/library/schema';

export interface OptionsScope {
  // The schema of the library
  defs: Defs;
  // The names of the pieces of the project, by folder, for options that name a piece
  pieces: Record<string, string[]>;
  // The names of the parts of the piece itself, by kind, for options that name a part, e.g. the
  // component that a traced disk follows
  parts?: Record<string, string[]>;
  // The text in the box of a number that is not given, e.g. 'auto' for a galaxy, where the library
  // then works out the value
  emptyNumber?: string;
  // The options that the data of a fit provide while the piece does not give them
  fromData?: string[];
  // The units that a new quantity starts with, if the option takes one of them. By default it
  // starts with the first unit that the option takes.
  units?: string[];
  // Whether numbers have a slider where this makes sense (see sliderOf)
  hasSliders?: boolean;
}

export const OptionsContext = createContext<OptionsScope | null>(null);

export function useOptionsScope(): OptionsScope {
  const scope = useContext(OptionsContext);
  if (scope === null) throw new Error('a row of an option is used out of a sheet of options');
  return scope;
}
