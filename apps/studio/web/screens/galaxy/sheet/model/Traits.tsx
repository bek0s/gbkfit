// The traits of a component, e.g. its velocity, and the heights that go with them.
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

// A list of traits, an item: the rows of each, with the height paired with it, or
// one that they share after them, and at their foot what adds one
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
      // One whose height must be given comes with it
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

// What gives heights to traits that have none, or has them share one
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

// Types that people know as the profile of a trait
const isProfile = (family: string) => /^[rvdz]pt$/.test(family);

// A trait, or what else a part has of a type, e.g. the light profile of a spheroid:
// its type, and what removes it, its direction, and what its type takes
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

// The direction of a trait, one of those that its component takes, each with its
// mark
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

// The height of a trait, or the one that they share: its type, or none, if it can
// be, and what that takes
function Height({
  part,
  place,
  index,
  title,
}: {
  part: PartInfo;
  place: TraitPlace;
  // Of the trait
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
        // Apart from the name of its trait, over it
        titles={{ name: 'Height name' }}
        limit={typeof zmax === 'number' ? zmax : undefined}
        onChange={set}
      />
    </>
  );
}
