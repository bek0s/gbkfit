// The picture of a galaxy of a fit, small, beside its name in the recipe:
// the light of its model.
import { blockPath, useGalaxyRender, usePiece, useProject } from '../../api/queries';
import { isObject } from '../../components/schema';
import { Thumbnail } from '../../components/Thumbnail';
import type { Item, Options } from './recipe';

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
  const info = useProject(project).data;
  const values = usePiece(
    item.piece !== null && valued.has(item.piece)
      ? blockPath(project, info, 'params', item.piece)
      : null,
  ).data;
  const properties = isObject(values) && isObject(values.properties) ? values.properties : {};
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
