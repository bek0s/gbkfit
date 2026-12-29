// The picture of a galaxy of a fit, small, beside its name in the recipe:
// the light of its model.
import type { Item, Options } from '@/entities/fit/recipe';
import { isObject } from '@/entities/library/schema';
import { usePiece } from '@/entities/piece/queries';
import { Thumbnail } from '@/features/viewers/Thumbnail';
import { useGalaxyRender } from '@/shared/api/queries';

// A galaxy of the fit drawn small: its light, at the values of its piece
// (params/<piece>, if it has them), as its own screen shows it
export function GalaxyPicture({
  project,
  item,
  options,
  valued,
  size,
  label,
}: {
  project: string;
  item: Item;
  options: Options | null;
  valued: Set<string>;
  size?: number;
  label: string;
}) {
  const hasValues = item.piece !== null && valued.has(item.piece);
  const values = usePiece(project, 'params', hasValues ? item.piece : null).data?.content;
  const properties = isObject(values?.properties) ? values.properties : {};
  const render = useGalaxyRender(project, options ?? undefined, properties, 'sky', 48).data;
  return (
    <Thumbnail
      values={render?.maps.light ?? null}
      width={render?.size ?? 0}
      height={render?.size ?? 0}
      size={size}
      label={`The light of the galaxy ${label}`}
    />
  );
}
