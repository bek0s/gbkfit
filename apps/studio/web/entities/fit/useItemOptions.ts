import type { Options } from '@/entities/library/schema';
import { usePieces } from '@/entities/piece/queries';
import { itemsOf, type Section } from './recipe/items';

// The options of each item of a section of a fit, in its order: those of its piece, or
// its own; null: not read yet
export function useItemOptions(
  project: string,
  setup: Options,
  section: Section,
): (Options | null)[] {
  const items = itemsOf(setup, section);
  const pieces = usePieces(
    project,
    section,
    items.map((item) => item.piece),
  );
  return items.map((item, i) => item.options ?? pieces[i]?.content ?? null);
}
