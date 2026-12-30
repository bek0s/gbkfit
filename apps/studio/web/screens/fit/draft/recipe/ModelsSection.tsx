import { depthText } from '@/entities/fit/recipe/depthOrder';
import {
  withItemName,
  withItemPlaced,
  withItems,
  withoutItem,
} from '@/entities/fit/recipe/itemEdits';
import { isRenamed, itemLabel, itemsOf, namesOfItems } from '@/entities/fit/recipe/items';
import { giversOf } from '@/entities/fit/recipe/layers';
import { useItemOptions } from '@/entities/fit/useItemOptions';
import { componentsOf } from '@/entities/galaxy/components';
import { piecesOf } from '@/entities/lens/pieces';
import { titled } from '@/entities/library/schema';
import { inSentence } from '@/shared/lib/format';
import type { Options } from '@/shared/lib/options';
import { AddMenu, nothingToAdd } from '@/shared/ui/sheet/AddMenu';
import { PartsSection } from '@/shared/ui/sheet/Part';
import { Fact } from '@/shared/ui/sheet/Row';
import { useRecipe } from './context';
import { GalaxyThumbnail } from './GalaxyThumbnail';
import { anotherOf, MARK, RecipePart } from './RecipePart';

type PlacedSection = 'galaxies' | 'lenses';

interface PlacedKind {
  title: string;
  // The name of one of them, alone and in a sentence
  one: string;
  kind: string;
  // The parts of one of them, and their family in the schema of the library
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

// The galaxies or the lenses of the model of the fit. Each is a piece of the project. If a fit has
// several, each has a name in the fit, and the names of its parameters start with it.
export function ModelsSection({ section }: { section: PlacedSection }) {
  const { project, setup, edit, isFixed, pieces, params, valued } = useRecipe();
  const { title, kind } = KINDS[section];
  const items = itemsOf(setup, section);
  const all = pieces[section] ?? [];
  const options = useItemOptions(project, setup, section);
  const add = (piece: string) =>
    edit((now) => withItemPlaced(now, section, piece, parametersOf(params, null), valued));
  return (
    <PartsSection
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
        <PlacedPart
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
    </PartsSection>
  );
}

function PlacedPart({
  section,
  index,
  options,
}: {
  section: PlacedSection;
  index: number;
  // Null while they are read
  options: Options | null;
}) {
  const { project, setup, edit, defs, pieces, params, valued } = useRecipe();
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
    <RecipePart
      folder={section}
      kind={kind}
      name={label}
      piece={item.piece}
      type={parts.join(', ')}
      picture={
        section === 'galaxies' ? (
          <GalaxyThumbnail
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
        ...anotherOf(kind, pieces[section] ?? [], item.piece, put),
        {
          label: 'Remove',
          onClick: () => edit((now) => withoutItem(now, section, index, parameters, valued)),
        },
      ]}
    >
      {isRenamed(item) && <Fact label={one}>{item.piece}</Fact>}
      <Fact label="Values">{valuesText(setup, item.piece, parameters, valued)}</Fact>
    </RecipePart>
  );
}

// The names of the parameters of an item of the fit, given the name of the item in the fit
const parametersOf = (params: { item: string; name: string }[], name: string | null): string[] =>
  params.filter(({ item }) => item === (name ?? '')).map((param) => param.name);

// A text that says where the values of the parameters of an item come from
function valuesText(
  setup: Options,
  piece: string | null,
  parameters: string[],
  valued: Set<string>,
): string {
  const { ofPiece, ofFit } = giversOf(setup, piece, parameters, valued);
  if (!ofPiece) return ofFit ? "This fit's own" : 'Its defaults';
  return ofFit ? `Of ${piece}, and this fit's own` : `Of ${piece}`;
}
