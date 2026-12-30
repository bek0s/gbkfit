// What the parts of the recipe of a new run share. The tab of the recipe gives it once for all.
import { createContext, useContext } from 'react';
import type { SetupParam } from '@/entities/fit/groups';
import type { Defs } from '@/entities/library/schema';
import type { SetupDescription } from '@/shared/api/contract';
import type { Options } from '@/shared/lib/options';

export interface RecipeScope {
  project: string;
  setup: Options;
  edit: (change: (setup: Options) => Options) => void;
  // Whether the data and the model are only shown, as in a fit that has runs
  isFixed: boolean;
  // The schema of the library. Undefined while it is read.
  defs: Defs | undefined;
  // The pieces of the project, by their folder
  pieces: Record<string, string[]>;
  // The pieces that have saved values
  valued: Set<string>;
  params: SetupParam[];
  // The options of each galaxy of the fit, in the same order. Null while they are read.
  galaxies: (Options | null)[];
  // The last description of the recipe by the library
  description: SetupDescription | undefined;
}

export const RecipeContext = createContext<RecipeScope | null>(null);

export function useRecipe(): RecipeScope {
  const scope = useContext(RecipeContext);
  if (scope === null) throw new Error('a part of a recipe is used out of its tab');
  return scope;
}
