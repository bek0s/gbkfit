import { depthText } from '@/entities/fit/recipe/depthOrder';
import {
  withItemName,
  withItemPlaced,
  withItems,
  withoutItem,
} from '@/entities/fit/recipe/itemEdits';
import { isRenamed, itemLabel, itemsOf, namesOfItems } from '@/entities/fit/recipe/items';
import { layeredPieces, ownProperties } from '@/entities/fit/recipe/layers';
import { useItemOptions } from '@/entities/fit/useItemOptions';
import { componentsOf } from '@/entities/galaxy/components';
import { piecesOf } from '@/entities/lens/pieces';
import { titled, type Options } from '@/entities/library/schema';
import { keyName } from '@/entities/parameter/params';
import { inSentence } from '@/shared/lib/format';
import { AddMenu, nothingToAdd } from '@/shared/ui/sheet/AddMenu';
import { PieceBlock } from '@/shared/ui/sheet/Piece';
import { Fact } from '@/shared/ui/sheet/Row';
import { useRecipe } from './context';
import { GalaxyPicture } from './GalaxyPicture';
import { anotherOf, MARK, RecipePiece } from './RecipePiece';

type PlacedSection = 'galaxies' | 'lenses';

interface PlacedKind {
  title: string;
  // What one is called, alone and in a sentence
  one: string;
  kind: string;
  // What it is made of, and the family of those in the library's schema
  partsOf: (options: Options) => Options[];
  family: string;
}

const KINDS: Record<PlacedSection, PlacedKind> = {
  galaxies: {
    title: 'Galaxies',
    one: 'Galaxy',
    kind: 'galaxy',
    partsOf: componentsOf,
    family: 'component',
  },
  lenses: {
    title: 'Lenses',
    one: 'Lens',
    kind: 'lens',
    partsOf: piecesOf,
    family: 'lens_piece',
  },
};

// The galaxies, or the lenses, that the model of the fit puts in place: each a piece of
// the project, under a name of its own in the fit where that needs one, which its
// parameters are then named after
export function ItemsBlock({ section }: { section: PlacedSection }) {
  const { project, setup, edit, isFixed, blocks, params, valued } = useRecipe();
  const { title, kind } = KINDS[section];
  const items = itemsOf(setup, section);
  const all = blocks[section] ?? [];
  const options = useItemOptions(project, setup, section);
  const add = (piece: string) =>
    edit((now) => withItemPlaced(now, section, piece, parametersOf(params, null), valued));
  return (
    <PieceBlock
      title={title}
      empty={items.length === 0}
      add={
        !isFixed && (
          <AddMenu
            label={`Add a ${kind}`}
            entries={
              all.length > 0
                ? all.map((name) => ({ label: name, onClick: () => add(name) }))
                : nothingToAdd(`No ${section} yet`)
            }
          />
        )
      }
    >
      {items.map((item, i) => (
        <PlacedPiece
          key={item.name ?? item.piece ?? i}
          section={section}
          index={i}
          options={options[i]}
        />
      ))}
      {section === 'galaxies' && Array.isArray(setup.depth_order) && (
        <Fact
          label="In front first"
          about="The order of the galaxies along the line of sight (depth_order)"
        >
          {depthText(setup.depth_order)}
        </Fact>
      )}
    </PieceBlock>
  );
}

function PlacedPiece({
  section,
  index,
  options,
}: {
  section: PlacedSection;
  index: number;
  // null: not read yet
  options: Options | null;
}) {
  const { project, setup, edit, defs, blocks, params, valued } = useRecipe();
  const { one, kind, partsOf, family } = KINDS[section];
  const items = itemsOf(setup, section);
  const item = items[index];
  const label = itemLabel(item);
  const parameters = parametersOf(params, item.name);
  const parts = (options ? partsOf(options) : []).flatMap(({ type }) =>
    typeof type === 'string' ? [inSentence(titled(defs, family, type).label)] : [],
  );
  const put = (piece: string) =>
    edit((now) => withItems(now, section, items.with(index, { ...item, piece }), valued));
  return (
    <RecipePiece
      folder={section}
      kind={kind}
      name={label}
      piece={item.piece}
      type={parts.join(', ')}
      picture={
        section === 'galaxies' ? (
          <GalaxyPicture
            project={project}
            item={item}
            options={options}
            valued={valued}
            size={MARK}
            label={label}
          />
        ) : undefined
      }
      path={[section, index]}
      onRename={
        item.name === null
          ? undefined
          : (name) => edit((now) => withItemName(now, section, index, name, parameters, valued))
      }
      taken={namesOfItems(setup)}
      menu={[
        ...anotherOf(kind, blocks[section] ?? [], item.piece, put),
        {
          label: 'Remove',
          onClick: () => edit((now) => withoutItem(now, section, index, parameters, valued)),
        },
      ]}
    >
      {isRenamed(item) && <Fact label={one}>{item.piece}</Fact>}
      <Fact label="Values">{valuesText(setup, item.piece, parameters, valued)}</Fact>
    </RecipePiece>
  );
}

// The names of the parameters of an item of the fit, by its name in it
const parametersOf = (params: { item: string; name: string }[], name: string | null): string[] =>
  params.filter(({ item }) => item === (name ?? '')).map((param) => param.name);

// Where the values of the parameters of an item come from
function valuesText(
  setup: Options,
  piece: string | null,
  parameters: string[],
  valued: Set<string>,
): string {
  const hasOwn = Object.keys(ownProperties(setup)).some((key) => parameters.includes(keyName(key)));
  if (piece === null || !valued.has(piece) || !layeredPieces(setup).has(piece))
    return hasOwn ? "This fit's own" : 'Its defaults';
  return hasOwn ? `Of ${piece}, and this fit's own` : `Of ${piece}`;
}
