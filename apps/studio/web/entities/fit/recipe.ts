// The recipe of a fit: a setup of the project, as its screen edits it.
//
// Its galaxies, lenses and observations are items: a piece of the project
// by name, the piece under a name of the fit ({name, use}: with several
// galaxies, each needs one, which prefixes its parameters), or options in
// place. Its section params is a list of layers, a later one replacing
// what an earlier one gives: the values of each galaxy and lens, kept with
// its piece by the Studio's convention (params/<piece>, in its own names,
// as its screen writes them), which the screen lays out from the items (a
// piece for one galaxy without a name, else {of: <name>, use: <piece>});
// the layers the user wrote, kept as they are; and the fit's own layer,
// the last one in place (its properties, in the names of the fit), where
// the edits of the screen go. Its section datasets pairs its observations
// with data by position: at the place of each, a dataset of the project by
// name, one in place, or null (none); no section, no data at all. Its
// section seen says what each observation sees, by position too: names of
// galaxies and of components ('galaxy.component', or the component alone
// of one galaxy), or null (everything); no section, everything for all.
import { hashKey } from '@tanstack/react-query';
import { isObject, type Options } from '@/entities/library/schema';
import { keyName, withNames } from '@/entities/parameter/params';
import { freeName } from '@/entities/project/names';
import type { Place } from '@/shared/lib/problems';

export type { Options };

export interface Item {
  // (its name in the fit, if any; the piece it is, if not in place; its
  // options, if in place)
  name: string | null;
  piece: string | null;
  options: Options | null;
}

export type Section = 'galaxies' | 'lenses' | 'observations';

// The items of a section (a list, or one item)
export function itemsOf(setup: Options, section: Section): Item[] {
  const value = setup[section];
  const list = Array.isArray(value) ? value : value === undefined || value === null ? [] : [value];
  return list.map((item): Item => {
    if (typeof item === 'string') return { name: null, piece: item, options: null };
    if (isObject(item) && typeof item.use === 'string')
      return {
        name: typeof item.name === 'string' ? item.name : null,
        piece: item.use,
        options: null,
      };
    const options = isObject(item) ? item : {};
    return { name: typeof options.name === 'string' ? options.name : null, piece: null, options };
  });
}

// What an item of a fit is called: its name in the fit, else that of its
// piece, or, of one in place, that it is
export const IN_PLACE = 'written in the fit';
export const itemLabel = (item: Item) => item.name ?? item.piece ?? IN_PLACE;

// Whether an item has another name in the fit than its piece
export const isRenamed = (item: Item) =>
  item.name !== null && item.piece !== null && item.name !== item.piece;

// What the items of a fit and its datasets are called, by their paths
export function placesOf(setup: Options): Place[] {
  const kinds: [Section, string][] = [
    ['galaxies', 'galaxy'],
    ['lenses', 'lens'],
    ['observations', 'observation'],
  ];
  const items = kinds.flatMap(([section, kind]) =>
    itemsOf(setup, section).map((item, i) => ({
      path: [section, i],
      label: `The ${kind} ${itemLabel(item)}`,
    })),
  );
  const datasets = itemsOf(setup, 'observations').flatMap((_, i) => {
    const dataset = datasetOf(setup, i);
    return dataset === null
      ? []
      : [
          {
            path: ['datasets', i],
            label: `The dataset ${typeof dataset === 'string' ? dataset : IN_PLACE}`,
          },
        ];
  });
  return [...items, ...datasets];
}

function itemValue(item: Item): unknown {
  if (item.piece === null) return item.options ?? {};
  return item.name === null ? item.piece : { name: item.name, use: item.piece };
}

// The layer of the values of a galaxy or a lens that is a piece (see the
// head)
function itemLayer(item: Item): unknown {
  return item.name === null ? item.piece : { of: item.name, use: item.piece };
}

// The galaxies and lenses of a setup that are pieces
function pieceItems(setup: Options): Item[] {
  return (['galaxies', 'lenses'] as const)
    .flatMap((section) => itemsOf(setup, section))
    .filter((item) => item.piece !== null);
}

function layersOf(setup: Options): unknown[] {
  const params = setup.params;
  return Array.isArray(params) ? params : params === undefined || params === null ? [] : [params];
}

// The fit's own layer: the last layer in place that is of no item
function isOwn(layer: unknown): layer is Options {
  return isObject(layer) && !('of' in layer) && !('use' in layer);
}

// The setup with other layers: a section params that is the fit's own
// layer, not a list (e.g. of a fit written by hand), stays so while it is
// the only one
function withLayers(setup: Options, layers: unknown[]): Options {
  return {
    ...setup,
    params: isObject(setup.params) && layers.length === 1 && isOwn(layers[0]) ? layers[0] : layers,
  };
}

export function ownProperties(setup: Options): Options {
  const own = layersOf(setup).findLast(isOwn);
  return isObject(own?.properties) ? own.properties : {};
}

// The properties of the fit's own layer that hold whatever the layers
// before it give: all of them, where it is the last layer
function lastProperties(setup: Options): Options {
  return isOwn(layersOf(setup).at(-1)) ? ownProperties(setup) : {};
}

// The properties of parameters described of a setup (a description may be
// of the setup a moment ago), with those of the setup itself as they are
export function currentProperties(setup: Options, params: { properties: Options }[]): Options {
  return Object.assign({}, ...params.map((p) => p.properties), lastProperties(setup)) as Options;
}

// The keys of the fit's own layer that are of none of the parameters
// (e.g. of a component since taken out of a galaxy); none without any
// parameters (the library could not tell them)
export function leftoverKeys(setup: Options, params: { name: string }[]): string[] {
  if (params.length === 0) return [];
  const names = new Set(params.map((p) => p.name));
  return Object.keys(ownProperties(setup)).filter((key) => !names.has(keyName(key)));
}

// The setup with a property of the fit's own layer (none: taken out, the
// value of the layers before it showing again)
export function withOwnProperty(setup: Options, key: string, property: unknown): Options {
  const layers = [...layersOf(setup)];
  let at = layers.findLastIndex(isOwn);
  if (at < 0) {
    if (property === undefined) return setup;
    layers.push({ properties: {} });
    at = layers.length - 1;
  }
  const own = layers[at] as Options;
  const properties = { ...(isObject(own.properties) ? own.properties : {}) };
  if (property === undefined) delete properties[key];
  else properties[key] = property;
  layers[at] = { ...own, properties };
  return withLayers(setup, layers);
}

// The setup with the flux scales of its observations that nothing gives a
// value solved from the data, each by its solve (see the server's
// SetupParamInfo), written in the fit's own layer; and without the solves
// of the scales it no longer has. Given its parameters, as it is.
export function withSolves(
  setup: Options,
  params: { name: string; properties: Options; solve: Options | null }[],
): Options {
  const own = ownProperties(setup);
  const unset = params.filter((p) => needsSolve(p) && !(p.name in own));
  const gone = leftoverKeys(setup, params).filter(
    (key) => key.endsWith('_flux_scale') && isObject(own[key]) && 'solve' in own[key],
  );
  const solved = unset.reduce(
    (next, p) => withOwnProperty(next, p.name, { solve: p.solve }),
    setup,
  );
  return gone.reduce((next, key) => withOwnProperty(next, key, undefined), solved);
}

// Whether a parameter is a flux scale that nothing gives a value yet
export function needsSolve(param: { properties: Options; solve: Options | null }): boolean {
  return param.solve !== null && Object.keys(param.properties).length === 0;
}

// The setup with the items of a section, and the layers of the values of
// its galaxies and lenses laid out anew from them (those of the items
// before go, those of the items now come first; the others stay). A piece
// without saved values (see valued) has its layer too, for the fit to have
// them once they are saved; but not one that the setup had without it: a
// fit written by hand can give all the values itself.
export function withItems(
  setup: Options,
  section: Section,
  items: Item[],
  valued: Set<string>,
): Options {
  const next = { ...setup, [section]: items.map(itemValue) };
  const layers = layersOf(setup).map((layer) => JSON.stringify(layer));
  const before = pieceItems(setup).map((item) => ({
    piece: item.piece!,
    layer: JSON.stringify(itemLayer(item)),
  }));
  const without = before
    .filter(({ piece, layer }) => !valued.has(piece) && !layers.includes(layer))
    .map(({ piece }) => piece);
  const laid = pieceItems(next)
    .filter((item) => !without.includes(item.piece!))
    .map(itemLayer);
  const kept = layersOf(setup).filter((_, i) => !before.some(({ layer }) => layer === layers[i]));
  return withLayers(next, [...laid, ...kept]);
}

// The pieces of a setup whose values it takes: those with their layer (one
// written by hand can leave it out, and give all the values itself)
export function layeredPieces(setup: Options): Set<string> {
  const layers = layersOf(setup).map((layer) => JSON.stringify(layer));
  return new Set(
    pieceItems(setup).flatMap((item) =>
      layers.includes(JSON.stringify(itemLayer(item))) ? [item.piece!] : [],
    ),
  );
}

// The names that the items of a setup have: the library wants another for each of its
// galaxies, lenses and observations
export function namesOfItems(setup: Options): string[] {
  return (['galaxies', 'lenses', 'observations'] as const).flatMap((section) =>
    itemsOf(setup, section).flatMap(({ name }) => name ?? []),
  );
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
    return add(setup, freeName(piece, namesOfItems(setup)));
  const first = freeName(items[0].piece ?? 'galaxy', namesOfItems(setup));
  const named = withItemName(setup, section, 0, first, parameters, valued);
  return add(named, freeName(piece, namesOfItems(named)));
}

// The setup with an item of a section renamed (or named, from none), and
// what names it: the layers of its values, the keys of the fit's own
// layer of its parameters and the ties to them (their prefix, given the
// names of its parameters before), and the depth order
export function withItemName(
  setup: Options,
  section: Section,
  index: number,
  name: string | null,
  parameters: string[],
  valued: Set<string>,
): Options {
  const items = itemsOf(setup, section);
  const old = items[index].name;
  const prefix = (n: string | null) => (n === null ? '' : `${n}_`);
  items[index] = {
    ...items[index],
    name,
    options: items[index].options && { ...items[index].options, name: name ?? undefined },
  };
  let next = withItems(setup, section, items, valued);
  const renamed = (text: string) =>
    parameters.includes(keyName(text)) ? prefix(name) + text.slice(prefix(old).length) : text;
  for (const [key, property] of Object.entries(ownProperties(next))) {
    const own = typeof property === 'string' ? withNames(property, renamed) : property;
    next = withOwnProperty(
      renamed(key) === key ? next : withOwnProperty(next, key, undefined),
      renamed(key),
      own,
    );
  }
  if (section === 'galaxies' && old !== null) next = withDepthRenamed(next, old, name);
  if (section === 'galaxies') next = withSeenRenamed(next, old, name);
  return next;
}

// The setup without an item of a section, nor what names it: the keys of
// the fit's own layer of its parameters (given their names), and of a
// galaxy, its place in the depth order and what the observations see of
// it (one that saw nothing else sees everything)
export function withoutItem(
  setup: Options,
  section: Section,
  index: number,
  parameters: string[],
  valued: Set<string>,
): Options {
  const items = itemsOf(setup, section);
  const old = items[index].name;
  let next = withItems(
    setup,
    section,
    items.filter((_, i) => i !== index),
    valued,
  );
  for (const key of Object.keys(ownProperties(next))) {
    if (parameters.includes(keyName(key))) next = withOwnProperty(next, key, undefined);
  }
  if (section === 'galaxies' && old !== null) {
    const others = (names: string[]) => names.filter((entry) => entry.split('.', 1)[0] !== old);
    next = withSeens(
      withDepthRenamed(next, old, null),
      seensOf(next).map((names) => (names && others(names).length ? others(names) : null)),
    );
  }
  return next;
}

// The setup with a galaxy of its depth order renamed, or taken out
// (null), in its groups ({name: [galaxies]}) too: a group left with one
// galaxy is that galaxy alone (a group needs two), and an order left with
// none is no order
function withDepthRenamed(setup: Options, old: string, name: string | null): Options {
  if (!Array.isArray(setup.depth_order)) return setup;
  const renamed = (names: unknown[]) =>
    names.flatMap((n) => (n !== old ? [n] : name === null ? [] : [name]));
  const order = setup.depth_order.flatMap((item) => {
    const group = isObject(item) ? Object.entries(item) : [];
    if (group.length !== 1 || !Array.isArray(group[0][1])) return renamed([item]);
    const [[title, galaxies]] = group as [string, unknown[]][];
    const members = renamed(galaxies);
    return members.length < 2 && galaxies.length >= 2 ? members : [{ [title]: members }];
  });
  if (order.length) return { ...setup, depth_order: order };
  const { depth_order: _, ...rest } = setup;
  return rest;
}

// The depth order of a setup as people read it, in front first: its
// galaxies, and its groups of galaxies (e.g. 'merger (a, b)')
export function depthText(order: unknown[]): string {
  return order
    .map((item) => {
      const group = isObject(item) ? Object.entries(item) : [];
      return group.length === 1 && Array.isArray(group[0][1])
        ? `${group[0][0]} (${group[0][1].join(', ')})`
        : String(item);
    })
    .join(' › ');
}

// The setup with what its observations see of a galaxy renamed: its name,
// and the galaxy of its components ('galaxy.component'); a galaxy named
// from none (the one of the fit, as a second comes) qualifies the names
// of its components, and one that loses its name (the only one left)
// takes its own off them (the galaxy whole is then everything)
function withSeenRenamed(setup: Options, old: string | null, name: string | null): Options {
  const rename = (entry: string): string | null => {
    const [galaxy, component] = entry.includes('.') ? entry.split('.', 2) : [null, entry];
    if (old === null) return name !== null && galaxy === null ? `${name}.${component}` : entry;
    if (galaxy === old) return name === null ? component : `${name}.${component}`;
    return entry !== old ? entry : name;
  };
  const renamed = (names: string[]) => names.map(rename).filter((entry) => entry !== null);
  return withSeens(
    setup,
    seensOf(setup).map((names) => (names && renamed(names).length ? renamed(names) : null)),
  );
}

// The section datasets: the data of the observations, by position (a
// list, or one item; none: no section)
function datasetsOf(setup: Options): unknown[] {
  const value = setup.datasets;
  return Array.isArray(value) ? value : value === undefined ? [] : [value];
}

// The data the observation at an index is paired with (null: none)
export function datasetOf(setup: Options, index: number): unknown {
  return datasetsOf(setup)[index] ?? null;
}

// The setup with its section datasets of the data of its observations, by
// position: none if no observation has any
function withDatasets(setup: Options, datasets: unknown[]): Options {
  const { datasets: _old, ...rest } = setup;
  return datasets.some((dataset) => dataset !== null) ? { ...rest, datasets } : rest;
}

// The data of every observation, at its place (null: none), for a number
// of them
function datasetsFor(setup: Options, count: number): unknown[] {
  const datasets = datasetsOf(setup);
  return Array.from({ length: count }, (_, i) => datasets[i] ?? null);
}

// The setup with the observation at an index paired with a dataset of the
// project (by name; null: with none)
export function withDataset(setup: Options, index: number, dataset: string | null): Options {
  const datasets = datasetsFor(setup, itemsOf(setup, 'observations').length);
  datasets[index] = dataset;
  return withDatasets(setup, datasets);
}

// The setup with the data of two observations swapped (e.g. a dataset
// moved to another observation, which gives its own, if any, in return)
export function withDatasetsSwapped(setup: Options, first: number, second: number): Options {
  const datasets = datasetsFor(setup, itemsOf(setup, 'observations').length);
  [datasets[first], datasets[second]] = [datasets[second], datasets[first]];
  return withDatasets(setup, datasets);
}

// The section seen: what each observation sees, by position (names, or
// null: everything; a list, or none: no section)
function seensOf(setup: Options): (string[] | null)[] {
  const value = setup.seen;
  if (!Array.isArray(value)) return [];
  return value.map((item) =>
    typeof item === 'string' ? [item] : Array.isArray(item) ? item.map(String) : null,
  );
}

// What the observation at an index sees (null: everything)
export function seenOf(setup: Options, index: number): string[] | null {
  return seensOf(setup)[index] ?? null;
}

// The setup with its section seen: none if every observation sees
// everything
function withSeens(setup: Options, seens: (string[] | null)[]): Options {
  const { seen: _old, ...rest } = setup;
  return seens.some((names) => names !== null) ? { ...rest, seen: seens } : rest;
}

// What every observation sees, at its place (null: everything), for a
// number of them
function seensFor(setup: Options, count: number): (string[] | null)[] {
  const seens = seensOf(setup);
  return Array.from({ length: count }, (_, i) => seens[i] ?? null);
}

// The setup with what the observation at an index sees (names of
// galaxies and components; none or null: everything)
export function withSeen(setup: Options, index: number, names: string[] | null): Options {
  const seens = seensFor(setup, itemsOf(setup, 'observations').length);
  seens[index] = names && names.length ? names : null;
  return withSeens(setup, seens);
}

// The setup with an observation of a piece added, without data, seeing
// everything
export function withObservation(setup: Options, piece: string, valued: Set<string>): Options {
  const items = itemsOf(setup, 'observations');
  const next = withItems(
    setup,
    'observations',
    [...items, { name: null, piece, options: null }],
    valued,
  );
  return withSeens(
    withDatasets(next, datasetsFor(setup, items.length + 1)),
    seensFor(setup, items.length + 1),
  );
}

// The setup with what a value that the data have and the model has not
// counts as (in errors), of one whose likelihood is not given: maps have
// such values (e.g. the velocity of a pixel without light), and need it
const MISSING_RESIDUAL = 3;

export function withMissingResidual(setup: Options): Options {
  return setup.likelihoods === undefined
    ? { ...setup, likelihoods: { type: 'gauss', missing_residual: MISSING_RESIDUAL } }
    : setup;
}

// The setup without the observation at an index, and without its data
// and what it sees
export function withoutObservation(setup: Options, index: number, valued: Set<string>): Options {
  const items = itemsOf(setup, 'observations');
  const next = withItems(
    setup,
    'observations',
    items.filter((_, i) => i !== index),
    valued,
  );
  const kept = <T>(list: T[]) => list.filter((_, i) => i !== index);
  return withSeens(
    withDatasets(next, kept(datasetsFor(setup, items.length))),
    kept(seensFor(setup, items.length)),
  );
}

// What gives a parameter its properties, for people: the fit's own layer
// (the setup itself), the values of a piece, or none (null)
export function sourceOf(
  source: string | null | undefined,
  setupFile: string,
): { label: string; own: boolean } | null {
  if (!source) return null;
  if (source === setupFile) return { label: 'this fit', own: true };
  const match = /^params\/(.+)\.(yaml|json)$/.exec(source);
  return { label: match ? match[1] : source, own: false };
}

// The setup with what a run had of the parameters that it has too (names:
// all of its own), as the recipe of the run says it (resolved: the
// properties of every parameter in one layer, e.g. at its best fit), in the
// fit's own layer; not a tie to a parameter that it has not
export function withValuesOf(setup: Options, names: string[], recipe: Options): Options {
  const given =
    isObject(recipe.params) && isObject(recipe.params.properties) ? recipe.params.properties : {};
  const ofRun = new Set(Object.keys(given).map(keyName));
  const has = (name: string) => names.includes(keyName(name));
  const isKnown = (property: unknown) => {
    let known = true;
    if (typeof property === 'string')
      withNames(property, (name) => ((known &&= has(name) || !ofRun.has(keyName(name))), name));
    return known;
  };
  const taken = Object.entries(given).filter(([key, property]) => has(key) && isKnown(property));
  const before = Object.keys(ownProperties(setup)).filter((key) =>
    taken.some(([other]) => keyName(other) === keyName(key)),
  );
  const cleared = before.reduce((next, key) => withOwnProperty(next, key, undefined), setup);
  return taken.reduce((next, [key, property]) => withOwnProperty(next, key, property), cleared);
}

// The setup with the fitter and the bootstrap of a run, as its recipe has
// them (in place); a fitter of the project stays, if it is the same (shared:
// its options)
export function withFitterOf(
  setup: Options,
  recipe: Options,
  shared: Options | null | undefined,
): Options {
  const isSame =
    typeof setup.fitter === 'string' &&
    isObject(shared) &&
    hashKey([shared]) === hashKey([recipe.fitter]);
  const next = isSame || recipe.fitter === undefined ? setup : { ...setup, fitter: recipe.fitter };
  return recipe.bootstrap == null
    ? withoutKey(next, 'bootstrap')
    : { ...next, bootstrap: recipe.bootstrap };
}

// Options without one of them
export function withoutKey(options: Options, key: string): Options {
  const { [key]: _, ...rest } = options;
  return rest;
}
