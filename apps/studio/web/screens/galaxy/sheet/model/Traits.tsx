// The traits of a component, e.g. its velocity, and the heights that belong to them
import { withDirection, type PartInfo } from '@/entities/galaxy/parts';
import {
  asHeights,
  isHeightShared,
  newHeight,
  withHeight,
  withHeightShared,
  withoutTrait,
  withTrait,
  type TraitPlace,
} from '@/entities/galaxy/traits';
import { startOf } from '@/entities/library/newItems';
import { choicesOf, memberOf, propertiesOf } from '@/entities/library/schema';
import { inSentence } from '@/shared/lib/format';
import { asList, getAt, isObject, type Options, type Path } from '@/shared/lib/options';
import { Button } from '@/shared/ui/button/Button';
import { RemoveButton } from '@/shared/ui/button/RemoveButton';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { AddButton } from '@/shared/ui/sheet/AddMenu';
import { Row } from '@/shared/ui/sheet/Row';
import { useGalaxySheet } from '../context';
import { AddTyped } from './AddPart';
import { DirectionMark } from './DirectionMark';
import { PartMemberRows, TypeRow } from './Member';
import { PartItem, ItemPart, useShowItem } from './PartItem';
import { itemsWords, keysOf } from './words';

// A list of traits as an item. Each trait has its rows and those of its height. If the traits share
// a height, its rows come last.
export function Traits({ id, part, base }: { id: string; part: PartInfo; base: Path }) {
  const { defs, draft, options } = useGalaxySheet();
  const show = useShowItem();
  const { heights } = part;
  const family = part.family!;
  const place: TraitPlace = {
    traits: [...base, part.option],
    heights: heights && [...base, heights.option],
  };
  const traits = asList(getAt(options, place.traits));
  const isShared = isHeightShared(options, place);
  const given = asHeights(place.heights && getAt(options, place.heights));
  const hasHeight = (i: number) =>
    heights !== null && !isShared && (!heights.nullable || isObject(given[i]));
  const add = (type: string) => {
    const names = traits.map(({ name }) => String(name ?? ''));
    const trait = withDirection(startOf(defs, family, type, names), part);
    draft.edit(({ options }) => {
      // The height of the new trait, if every trait must have one
      const height = heights && !heights.nullable ? newHeight(defs, options, place, heights) : null;
      return { options: withTrait(options, place, trait, height) };
    });
    show(id);
  };
  return (
    <PartItem
      id={id}
      title={part.title}
      about={part.description}
      keys={keysOf(part.title, [part.option, ...(heights ? [heights.option] : [])])}
      path={place.traits}
      other={place.heights ?? undefined}
      summary={
        traits.length === 0 ? 'none' : itemsWords(defs, part, getAt(options, base) as Options)
      }
      add={
        <>
          <AddTyped part={part} onAdd={add} />
          {heights && <HeightActions part={heights} place={place} />}
        </>
      }
    >
      {traits.map((_, i) => (
        <ItemPart key={i}>
          <Trait
            part={part}
            path={[...place.traits, i]}
            onRemove={() => draft.edit(({ options }) => withoutTrait(options, place, i))}
          />
          {hasHeight(i) && <Height part={heights!} place={place} index={i} title="Height" />}
        </ItemPart>
      ))}
      {heights && isShared && (
        <ItemPart>
          <Height part={heights} place={place} index={0} title="Height of all" />
        </ItemPart>
      )}
    </PartItem>
  );
}

// The button that adds heights to traits without any. If there are heights, it switches between one
// for all and one for each.
function HeightActions({ part, place }: { part: PartInfo; place: TraitPlace }) {
  const { defs, draft, options, set } = useGalaxySheet();
  const path = place.heights!;
  const given = getAt(options, path);
  const isShared = isHeightShared(options, place);
  if (part.nullable && !asHeights(given).some(isObject))
    return (
      <AddButton
        what="height"
        title={part.description}
        onClick={() => set(path, newHeight(defs, options, place, part))}
      />
    );
  if (given === undefined || asList(getAt(options, place.traits)).length < 2) return null;
  return (
    <Button
      kind="text"
      onClick={() =>
        draft.edit(({ options }) => ({
          options: withHeightShared(
            options,
            place,
            !isShared,
            newHeight(defs, options, place, part),
          ),
        }))
      }
    >
      {isShared ? 'A height for each' : 'One height for all'}
    </Button>
  );
}

// Families whose types are commonly called profiles
const isProfile = (family: string) => /^[rvdz]pt$/.test(family);

// The rows of a trait, or of another part that has a type, e.g. the light profile of a spheroid:
// the type, the direction, and the options and parameters of the type
export function Trait({
  part,
  path,
  onRemove,
}: {
  part: PartInfo;
  path: Path;
  onRemove?: () => void;
}) {
  const { options, set } = useGalaxySheet();
  const family = part.family!;
  return (
    <>
      <TypeRow
        family={family}
        types={part.types}
        value={getAt(options, path)}
        onChange={(next) => set(path, next)}
        title={isProfile(family) ? 'Profile' : 'Type'}
        label={`The type of the ${inSentence(part.title)}`}
        end={onRemove && <RemoveButton label="Remove it" onClick={onRemove} />}
      />
      {part.directions && <DirectionRow part={part} path={path} taken={part.directions} />}
      <PartMemberRows family={family} path={path} apart={part.directions ? ['direction'] : []} />
    </>
  );
}

// The direction of a trait. The menu has only the directions that the component supports.
function DirectionRow({ part, path, taken }: { part: PartInfo; path: Path; taken: string[] }) {
  const { defs, options, set } = useGalaxySheet();
  const trait = getAt(options, path);
  if (!isObject(trait)) return null;
  const node = propertiesOf(memberOf(defs, part.family!, trait.type)).direction;
  const directions = choicesOf(node)?.filter(({ value }) => taken.includes(String(value))) ?? [];
  if (directions.length === 0) return null;
  const direction = String(trait.direction ?? node.default ?? '');
  const title = directions.find(({ value }) => value === direction)?.title ?? direction;
  return (
    <Row
      label="Direction"
      control={
        <ChoiceBox
          label="Its direction"
          text={
            <>
              <DirectionMark direction={direction} />
              {title}
            </>
          }
          title={title}
          entries={directions.map((each) => ({
            label: each.title,
            current: each.value === direction,
            onClick: () => set(path, { ...trait, direction: each.value }),
          }))}
        />
      }
    />
  );
}

// The rows of the height of a trait, or of the height that all traits share: the type, or none if a
// height is not required, and the options of the type
function Height({
  part,
  place,
  index,
  title,
}: {
  part: PartInfo;
  place: TraitPlace;
  // The position of the trait in the list
  index: number;
  title: string;
}) {
  const { draft, options } = useGalaxySheet();
  const path = [...place.heights!, index];
  const value = getAt(options, path);
  const zmax = isObject(value) ? value.zmax : undefined;
  const set = (height: Options | undefined) =>
    draft.edit(({ options }) => ({ options: withHeight(options, place, index, height ?? null) }));
  return (
    <>
      <TypeRow
        family={part.family!}
        types={part.types}
        value={value}
        onChange={set}
        title={title}
        about={part.title}
        label={part.title}
        none={part.nullable ? 'Constant' : undefined}
      />
      <PartMemberRows
        family={part.family!}
        path={path}
        // The trait above has a name of its own, so this title says whose name it is
        titles={{ name: 'Height name' }}
        limit={typeof zmax === 'number' ? zmax : undefined}
        onChange={set}
      />
    </>
  );
}
