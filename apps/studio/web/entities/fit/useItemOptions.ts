import { usePieces } from '@/entities/piece/queries';
import type { Options } from '@/shared/lib/options';
import { itemsOf, type RecipeSection } from './recipe/items';

// The options of each item in a section of a fit, in their order. They come from the piece, or from
// the setup itself. null for a piece that is not read yet.
export function useItemOptions(
  project: string,
  setup: Options,
  section: RecipeSection,
): (Options | null)[] {
  const items = itemsOf(setup, section);
  const pieces = usePieces(
    project,
    section,
    items.map((item) => item.piece),
  );
  return items.map((item, i) => item.options ?? pieces[i]?.content ?? null);
}
