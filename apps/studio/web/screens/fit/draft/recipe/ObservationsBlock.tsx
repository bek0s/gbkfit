import { withItems, withObservation, withoutObservation } from '@/entities/fit/recipe/itemEdits';
import { isRenamed, itemLabel, itemsOf } from '@/entities/fit/recipe/items';
import { seenOf, withSeen } from '@/entities/fit/recipe/seen';
import { useItemOptions } from '@/entities/fit/useItemOptions';
import { componentsOf } from '@/entities/galaxy/components';
import { isObject, titled, type Options } from '@/entities/library/schema';
import { inSentence } from '@/shared/lib/format';
import { MultiSelect } from '@/shared/ui/field/Select';
import { AddMenu, nothingToAdd } from '@/shared/ui/sheet/AddMenu';
import { PieceBlock } from '@/shared/ui/sheet/Piece';
import { Fact, Row } from '@/shared/ui/sheet/Row';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useRecipe } from './context';
import { anotherOf, RecipePiece } from './RecipePiece';
import { useComing } from './useComing';
import { errorsText, gridText } from './words';

// The observations of the model of the fit, how it is seen
export function ObservationsBlock() {
  const { project, setup, isFixed, blocks, valued } = useRecipe();
  const coming = useComing();
  const items = itemsOf(setup, 'observations');
  const options = useItemOptions(project, setup, 'observations');
  const all = blocks.observations ?? [];
  // How many of the same piece come before one, as a fit can have several
  const placeOf = (i: number) =>
    items.slice(0, i).filter((each) => each.piece === items[i].piece).length;
  return (
    <PieceBlock
      title="Observations"
      empty={items.length === 0}
      add={
        !isFixed && (
          <AddMenu
            label="Add an observation"
            entries={
              all.length > 0
                ? all.map((name) => ({
                    label: name,
                    onClick: () => void coming(name, (now) => withObservation(now, name, valued)),
                  }))
                : nothingToAdd('No observations yet')
            }
          />
        )
      }
    >
      {items.map((item, i) => (
        <ObservationPiece
          key={`${item.name ?? item.piece} ${placeOf(i)}`}
          index={i}
          options={options[i]}
        />
      ))}
    </PieceBlock>
  );
}

// One of them: what it sees of the galaxies, the errors of its data, the noise of its
// mock data and its grid
function ObservationPiece({
  index,
  options,
}: {
  index: number;
  // null: not read yet
  options: Options | null;
}) {
  const { setup, edit, defs, blocks, valued, galaxies, description } = useRecipe();
  const coming = useComing();
  const items = itemsOf(setup, 'observations');
  const item = items[index];
  const { type, noise } = options ?? {};
  const errors = description?.errors[index];
  const sampling = description?.observations[index];
  const put = (piece: string) =>
    void coming(piece, (now) =>
      withItems(now, 'observations', items.with(index, { ...item, piece }), valued),
    );
  return (
    <RecipePiece
      folder="observations"
      kind="observation"
      name={itemLabel(item)}
      piece={item.piece}
      type={typeof type === 'string' ? inSentence(titled(defs, 'observation', type).label) : ''}
      path={['observations', index]}
      catches={['seen', index]}
      menu={[
        ...anotherOf('observation', blocks.observations ?? [], item.piece, put),
        { label: 'Remove', onClick: () => edit((now) => withoutObservation(now, index, valued)) },
      ]}
    >
      {isRenamed(item) && <Fact label="Observation">{item.piece}</Fact>}
      <ProblemField
        path={['seen', index]}
        catches={['seen']}
        label={`What observation ${index + 1} sees`}
      >
        <Row
          label="Sees"
          control={
            <MultiSelect
              label="What the observation sees of the galaxies"
              options={seeableOf(setup, galaxies)}
              value={seenOf(setup, index) ?? []}
              all="everything"
              onChange={(names) =>
                edit((now) => withSeen(now, index, names.length > 0 ? names : null))
              }
            />
          }
        />
      </ProblemField>
      {errors && (
        <Fact label="Errors" about="The errors of its data, as the fit counts them: their noise">
          {errorsText(errors)}
        </Fact>
      )}
      <Fact label="Noise" about="The noise of its mock data (its option noise)">
        {typeof noise === 'string'
          ? noise
          : isObject(noise)
            ? `Its own, ${String(noise.type)}`
            : 'None'}
      </Fact>
      {sampling && (
        <Fact
          label="Grid"
          about="Its pixels and channels, as the fit makes them: those of its dataset, if it has one"
        >
          {gridText(sampling) || 'Not known'}
        </Fact>
      )}
    </RecipePiece>
  );
}

// What the observations of a fit can see, by name: of one galaxy, its named components;
// of several, the galaxies, whole, and their named components, 'galaxy.component'
function seeableOf(setup: Options, galaxies: (Options | null)[]): string[] {
  const items = itemsOf(setup, 'galaxies');
  return items.flatMap((item, g) => {
    const options = galaxies[g];
    const components = (options ? componentsOf(options) : []).flatMap(({ name }) =>
      typeof name === 'string' ? [name] : [],
    );
    if (items.length === 1) return components;
    const name = item.name ?? (typeof options?.name === 'string' ? options.name : null);
    return name === null ? [] : [name, ...components.map((each) => `${name}.${each}`)];
  });
}
