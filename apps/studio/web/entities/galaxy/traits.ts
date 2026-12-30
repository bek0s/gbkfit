// Edits of the traits of a component, e.g. of its velocity, and of their heights. The heights are a
// list with one for each trait, or a single one that all traits share.
import { startOf } from '@/entities/library/newItems';
import { typesOf, type Defs } from '@/entities/library/schema';
import {
  asList,
  asOneOrList,
  getAt,
  isObject,
  setAt,
  type Options,
  type Path,
} from '@/shared/lib/options';
import type { GalaxyChange } from './edited';
import { inTurn, removedFrom } from './moves';
import type { PartInfo } from './parts';

// The paths to the traits and to their heights in the options of a galaxy; null if the traits have
// no heights
export interface TraitPlace {
  traits: Path;
  heights: Path | null;
}

const traitsAt = (options: Options, { traits }: TraitPlace) => asList(getAt(options, traits));

const heightsAt = (options: Options, { heights }: TraitPlace) =>
  heights === null ? undefined : getAt(options, heights);

// Whether several traits share one height
export function isHeightShared(options: Options, place: TraitPlace): boolean {
  return isObject(heightsAt(options, place)) && traitsAt(options, place).length > 1;
}

// Add a trait at the end, with its own height. The height is null if there is none, or if the
// traits share one.
export function withTrait(
  options: Options,
  place: TraitPlace,
  trait: Options,
  height: Options | null,
): Options {
  const next = setAt(options, place.traits, asOneOrList([...traitsAt(options, place), trait]));
  if (place.heights === null || height === null || isHeightShared(options, place)) return next;
  return setAt(next, place.heights, asOneOrList([...asList(heightsAt(options, place)), height]));
}

// Remove a trait and its own height. A shared height stays.
export function withoutTrait(options: Options, place: TraitPlace, index: number): GalaxyChange {
  const next = setAt(options, [...place.traits, index], undefined);
  const { heights } = place;
  if (heights === null || isHeightShared(options, place))
    return { options: next, moved: removedFrom(place.traits, index) };
  const isGiven = asHeights(heightsAt(options, place)).length > index;
  return {
    options: isGiven ? setAt(next, [...heights, index], undefined) : next,
    moved: inTurn([removedFrom(place.traits, index), removedFrom(heights, index)])!,
  };
}

// The height that a new trait starts with: a copy of the last height, or else a new one of the
// first type that the component accepts
export function newHeight(
  defs: Defs,
  options: Options,
  place: TraitPlace,
  { family, types }: PartInfo,
): Options | null {
  const last = asList(heightsAt(options, place)).at(-1);
  if (last) return structuredClone(last);
  const [first] = family === null ? [] : typesOf(defs, family, types);
  return first ? startOf(defs, family!, first.value) : null;
}

// Switch between one shared height, the first of the given ones, and a copy of the height for each
// trait. `start` is the height to use if there is none yet.
export function withHeightShared(
  options: Options,
  place: TraitPlace,
  isShared: boolean,
  start: Options | null,
): Options {
  const first = asList(heightsAt(options, place))[0] ?? start;
  const each = traitsAt(options, place).map(() => structuredClone(first));
  return setAt(options, place.heights!, isShared ? first : each);
}

// Set the height of one trait; null removes it. The other traits keep their heights, with null for
// those without one.
export function withHeight(
  options: Options,
  place: TraitPlace,
  index: number,
  height: Options | null,
): Options {
  const count = isHeightShared(options, place) ? 1 : traitsAt(options, place).length;
  const given = asHeights(heightsAt(options, place));
  const heights = Array.from({ length: Math.max(count, given.length, index + 1) }, (_, i) =>
    i === index ? height : (given[i] ?? null),
  );
  return setAt(
    options,
    place.heights!,
    heights.every((each) => each === null) ? undefined : asOneOrList(heights),
  );
}

// The heights as a list, with null for a trait without one
export function asHeights(given: unknown): unknown[] {
  if (Array.isArray(given)) return given;
  return given === undefined || given === null ? [] : [given];
}
