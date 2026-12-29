// What the parts of the recipe of a new run share, given once by its tab.
import { createContext, useContext } from 'react';
import type { SetupParam } from '@/entities/fit/groups';
import type { Options } from '@/entities/fit/recipe';
import type { Defs } from '@/entities/library/schema';
import type { useSetupDescription } from '@/shared/api/queries';

export type SetupDescription = NonNullable<ReturnType<typeof useSetupDescription>['data']>;

export interface RecipeScope {
  project: string;
  setup: Options;
  edit: (change: (setup: Options) => Options) => void;
  // Whether its data and its model are only read, as those of a fit with runs are
  isFixed: boolean;
  // The library's schema; undefined: not read yet
  defs: Defs | undefined;
  // The blocks of the project, by their folder
  blocks: Record<string, string[]>;
  // The pieces that have values saved
  valued: Set<string>;
  params: SetupParam[];
  // The options of each galaxy of the fit, in its order; null: not read yet
  galaxies: (Options | null)[];
  // The recipe as the library described it last
  description: SetupDescription | undefined;
}

export const RecipeContext = createContext<RecipeScope | null>(null);

export function useRecipe(): RecipeScope {
  const scope = useContext(RecipeContext);
  if (scope === null) throw new Error('a part of a recipe is used out of its tab');
  return scope;
}
