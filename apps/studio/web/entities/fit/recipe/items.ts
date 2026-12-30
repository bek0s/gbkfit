// The galaxies, lenses and observations of a fit. The recipe of a fit is a setup of the
// project, and these are its items: a piece of the project by name, a piece under a name
// of the fit ({name, use}: each of several galaxies needs a name, which prefixes its
// parameters), or options in place.
import { isObject, type Options } from '@/shared/lib/options';

export type RecipeSection = 'galaxies' | 'lenses' | 'observations';

export interface RecipeItem {
  // Its name in the fit, if any
  name: string | null;
  // The piece it is, or its options where it is in place
  piece: string | null;
  options: Options | null;
}

// The items of a section, which is a list or one item
export function itemsOf(setup: Options, section: RecipeSection): RecipeItem[] {
  const value = setup[section];
  const list = Array.isArray(value) ? value : value === undefined || value === null ? [] : [value];
  return list.map((item): RecipeItem => {
    if (typeof item === 'string') return { name: null, piece: item, options: null };
    if (isObject(item) && typeof item.use === 'string')
      return {
        name: typeof item.name === 'string' ? item.name : null,
        piece: item.use,
        options: null,
      };
    const options = isObject(item) ? item : {};
    return { name: typeof options.name === 'string' ? options.name : null, piece: null, options };
  });
}

// An item as a setup has it
export function itemValue(item: RecipeItem): unknown {
  if (item.piece === null) return item.options ?? {};
  return item.name === null ? item.piece : { name: item.name, use: item.piece };
}

// What an item of a fit is called: its name in the fit, else that of its piece, or, of
// one in place, that it is
export const IN_PLACE = 'written in the fit';
export const itemLabel = (item: RecipeItem) => item.name ?? item.piece ?? IN_PLACE;

// Whether an item has another name in the fit than its piece
export const isRenamed = (item: RecipeItem) =>
  item.name !== null && item.piece !== null && item.name !== item.piece;

// The names that the items of a setup have: the library wants another for each of its
// galaxies, lenses and observations
export function namesOfItems(setup: Options): string[] {
  return (['galaxies', 'lenses', 'observations'] as const).flatMap((section) =>
    itemsOf(setup, section).flatMap(({ name }) => name ?? []),
  );
}
