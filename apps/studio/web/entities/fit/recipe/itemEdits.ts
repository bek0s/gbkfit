// The edits of the items of a fit, which keep all that names them right: the layers of
// their values, the fit's own values and the ties between them, the depth order, and the
// data and the sight of each observation.
import { keyName } from '@/entities/parameter/param';
import { withTiesRenamed } from '@/entities/parameter/ties';
import { pieceNameOf } from '@/entities/project/names';
import { freeName } from '@/shared/lib/freeName';
import type { Options } from '@/shared/lib/options';
import { withDataset, withDatasets } from './datasets';
import { withDepthRenamed } from './depthOrder';
import { itemsOf, itemValue, namesOfItems, type RecipeItem, type RecipeSection } from './items';
import { ownProperties, withOwnProperty, withPieceLayers } from './layers';
import { withoutSeen, withSeen, withSeenRenamed, withSeens } from './seen';

// The setup with the items of a section, and the layers of their values. The valued are
// the pieces of the project with saved values.
export function withItems(
  setup: Options,
  section: RecipeSection,
  items: RecipeItem[],
  valued: Set<string>,
): Options {
  return withPieceLayers({ ...setup, [section]: items.map(itemValue) }, setup, valued);
}

// The setup with a piece put in place as one more galaxy or lens, under a free name.
// The only galaxy of a setup can be without one: as a second comes it is named too,
// given the names of its parameters before.
export function withItemPlaced(
  setup: Options,
  section: 'galaxies' | 'lenses',
  piece: string,
  parameters: string[],
  valued: Set<string>,
): Options {
  const items = itemsOf(setup, section);
  const add = (to: Options, name: string | null) =>
    withItems(to, section, [...itemsOf(to, section), { name, piece, options: null }], valued);
  if (section === 'galaxies' && items.length === 0) return add(setup, null);
  if (section === 'lenses' || items.length > 1 || items[0].name !== null)
    return add(setup, freeName(pieceNameOf(piece), namesOfItems(setup)));
  const first = freeName(pieceNameOf(items[0].piece ?? 'galaxy'), namesOfItems(setup));
  const named = withItemName(setup, section, 0, first, parameters, valued);
  return add(named, freeName(pieceNameOf(piece), namesOfItems(named)));
}

// The setup with an item of a section given another name, or none, given the names of its
// parameters before: their prefix is its name
export function withItemName(
  setup: Options,
  section: RecipeSection,
  index: number,
  name: string | null,
  parameters: string[],
  valued: Set<string>,
): Options {
  const items = itemsOf(setup, section);
  const { name: old, piece, options } = items[index];
  const item = { name, piece, options: options && { ...options, name: name ?? undefined } };
  let next = withItems(setup, section, items.with(index, item), valued);
  const prefix = (n: string | null) => (n === null ? '' : `${n}_`);
  const renamed = (text: string) =>
    parameters.includes(keyName(text)) ? prefix(name) + text.slice(prefix(old).length) : text;
  for (const [key, property] of Object.entries(ownProperties(next))) {
    const own = withTiesRenamed(property, renamed);
    if (renamed(key) !== key) next = withOwnProperty(next, key, undefined);
    next = withOwnProperty(next, renamed(key), own);
  }
  if (section !== 'galaxies') return next;
  return withSeenRenamed(old === null ? next : withDepthRenamed(next, old, name), old, name);
}

// The setup without an item of a section, given the names of its parameters
export function withoutItem(
  setup: Options,
  section: RecipeSection,
  index: number,
  parameters: string[],
  valued: Set<string>,
): Options {
  const items = itemsOf(setup, section);
  const { name } = items[index];
  let next = withItems(setup, section, items.toSpliced(index, 1), valued);
  for (const key of Object.keys(ownProperties(next)))
    if (parameters.includes(keyName(key))) next = withOwnProperty(next, key, undefined);
  return section === 'galaxies' && name !== null
    ? withoutSeen(withDepthRenamed(next, name, null), name)
    : next;
}

// The setup with an observation of a piece added, without data, seeing everything
export function withObservation(setup: Options, piece: string, valued: Set<string>): Options {
  const items = itemsOf(setup, 'observations');
  const added = [...items, { name: null, piece, options: null }];
  const next = withItems(setup, 'observations', added, valued);
  return withSeen(withDataset(next, items.length, null), items.length, null);
}

// The setup with another piece for the observation at an index, which keeps its name, its data
// and what it sees
export function withObservationPiece(
  setup: Options,
  index: number,
  piece: string,
  valued: Set<string>,
): Options {
  const items = itemsOf(setup, 'observations');
  return withItems(setup, 'observations', items.with(index, { ...items[index], piece }), valued);
}

// The setup without the observation at an index, nor its data and what it sees
export function withoutObservation(setup: Options, index: number, valued: Set<string>): Options {
  const items = itemsOf(setup, 'observations').toSpliced(index, 1);
  const alone = withSeens(
    withDatasets(setup, (datasets) => datasets.toSpliced(index, 1)),
    (seens) => seens.toSpliced(index, 1),
  );
  return withItems(alone, 'observations', items, valued);
}
