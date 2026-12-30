// The galaxies, lenses and observations of a fit. The recipe of a fit is a setup of the project,
// and these are its items. An item is the name of a piece, a piece with a name of its own in the
// fit ({name, use}), or a set of options that is written in the setup. If a fit has several
// galaxies, each needs a name, with which the names of its parameters begin.
import { isObject, type Options } from '@/shared/lib/options';

export type RecipeSection = 'galaxies' | 'lenses' | 'observations';

export interface RecipeItem {
  // The name in the fit, if the item has one
  name: string | null;
  // The name of the piece, or the options if the item is written in the setup
  piece: string | null;
  options: Options | null;
}

// The items of a section. The section can be a single item in place of a list.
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

// An item in the form of the setup
export function itemValue(item: RecipeItem): unknown {
  if (item.piece === null) return item.options ?? {};
  return item.name === null ? item.piece : { name: item.name, use: item.piece };
}

// The label of an item: its name in the fit, or else the name of the piece. An item without either
// is called 'written in the fit'.
export const IN_PLACE = 'written in the fit';
export const itemLabel = (item: RecipeItem) => item.name ?? item.piece ?? IN_PLACE;

// Whether the name of an item in the fit differs from the name of its piece
export const isRenamed = (item: RecipeItem) =>
  item.name !== null && item.piece !== null && item.name !== item.piece;

// The names of all galaxies, lenses and observations of a setup. The library requires that they all
// differ.
export function namesOfItems(setup: Options): string[] {
  return (['galaxies', 'lenses', 'observations'] as const).flatMap((section) =>
    itemsOf(setup, section).flatMap(({ name }) => name ?? []),
  );
}
